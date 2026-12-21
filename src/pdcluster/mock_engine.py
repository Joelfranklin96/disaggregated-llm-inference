"""Mock vLLM OpenAI server speaking the NixlConnector P/D protocol, for GPU-free testing.

Latencies are linear knobs, not a performance model of vLLM; they exist so routing, launcher
and harness logic can be exercised locally. Completions are a deterministic function of the
prompt, so aggregated and disaggregated paths must return identical text. Non-streamed
completions return vLLM-style logprobs (``logprobs``, ``return_tokens_as_token_ids``): each
position has a deterministic runner-up token and margin. ``flip_from`` makes an instance emit
the runner-up from that output position on, imitating a near-tie flip between two engines.

KV "transfer" is emulated over HTTP: the decode instance calls the prefill instance's
``/mock/kv_read`` (advertised via ``remote_host``/``remote_port``) to consume the KV lease,
then sleeps for the transfer time of the prompt's whole KV blocks at ``kv_bandwidth_gbps``.

Metrics use vLLM's names and labels so the benchmark harness and vLLM's Grafana dashboard work
unchanged against the mock. Histogram buckets are illustrative, not vLLM's exact ones.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

LATENCY_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 0.75, 1.0,
                   2.5, 5.0, 10.0, 20.0, 40.0, 80.0, 160.0)
TOKEN_BUCKETS = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000)
# NIXL buckets as exported by vLLM 0.35 (results/phase1/smoke_*/decode_nixl_metrics.txt)
NIXL_TIME_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 5.0)
NIXL_BYTES_BUCKETS = tuple(2048 * 4**k for k in range(12))


@dataclass
class MockConfig:
    role: str = "aggregated"
    engine_id: str = "mock-0"
    advertise_host: str = "127.0.0.1"
    port: int = 8000
    model: str = "mock-model"
    prefill_ms_per_token: float = 0.05
    decode_ms_per_token: float = 5.0
    kv_bytes_per_token: int = 131072  # Llama-3.1-8B, BF16
    kv_bandwidth_gbps: float = 10.0
    max_num_seqs: int = 64
    kv_capacity_tokens: int = 200_000
    kv_lease_s: float = 30.0
    block_size: int = 64  # observed for Llama-3.2-1B on vLLM 0.35 (Phase 1 session)
    flip_from: int = -1  # output position from which the runner-up token is emitted; -1: never


def count_tokens(prompt: Any) -> int:
    if isinstance(prompt, list):
        if prompt and isinstance(prompt[0], int):
            return len(prompt)
        prompt = " ".join(str(p) for p in prompt)
    return max(1, len(str(prompt).split()))


def deterministic_tokens(prompt: Any, n: int) -> list[str]:
    seed = json.dumps(prompt, sort_keys=True)
    return [
        " w" + hashlib.sha256(f"{seed}|{i}".encode()).hexdigest()[:6] for i in range(n)
    ]


def runner_up(prompt: Any, i: int) -> tuple[str, float, float]:
    """(runner-up token, top-1 logprob, top-1 minus top-2 margin) at output position ``i``."""
    seed = json.dumps(prompt, sort_keys=True)
    h = int(hashlib.sha256(f"{seed}|alt|{i}".encode()).hexdigest()[:12], 16)
    return f" a{h & 0xFFFFFF:06x}", -(h % 100) / 1000, (h >> 24) % 1000 / 100


def output_tokens(prompt: Any, n: int, flip_from: int = -1) -> list[str]:
    tokens = deterministic_tokens(prompt, n)
    if flip_from >= 0:
        tokens[flip_from:] = [runner_up(prompt, i)[0] for i in range(flip_from, n)]
    return tokens


def completion_logprobs(prompt: Any, tokens: list[str], top_n: int,
                        as_token_ids: bool) -> dict[str, Any]:
    """vLLM's completion logprobs layout: the chosen token first, then the other candidate."""
    def key(token: str) -> str:
        if as_token_ids:
            return f"token_id:{int(hashlib.sha256(token.encode()).hexdigest()[:6], 16)}"
        return token

    out: dict[str, Any] = {"text_offset": [], "token_logprobs": [], "tokens": [],
                           "top_logprobs": []}
    offset = 0
    for i, (chosen, top) in enumerate(zip(tokens, deterministic_tokens(prompt, len(tokens)),
                                          strict=True)):
        alt, lp, margin = runner_up(prompt, i)
        other = alt if chosen == top else top
        out["text_offset"].append(offset)
        out["token_logprobs"].append(lp)
        out["tokens"].append(key(chosen))
        out["top_logprobs"].append(
            dict(list({key(chosen): lp, key(other): lp - margin}.items())[:top_n]) or None)
        offset += len(chosen)
    return out


class MockEngine:
    def __init__(self, cfg: MockConfig):
        self.cfg = cfg
        self.registry = CollectorRegistry()
        self.labels = {"model_name": cfg.model, "engine": "0"}
        names = list(self.labels)
        reg = self.registry

        def gauge(name: str, doc: str) -> Gauge:
            return Gauge(name, doc, names, registry=reg).labels(**self.labels)

        def counter(name: str, doc: str) -> Counter:
            return Counter(name, doc, names, registry=reg).labels(**self.labels)

        def histogram(name: str, doc: str, buckets: tuple[float, ...]) -> Histogram:
            return Histogram(name, doc, names, buckets=buckets, registry=reg).labels(**self.labels)

        self.g_running = gauge("vllm:num_requests_running", "Requests in model execution")
        self.g_waiting = gauge("vllm:num_requests_waiting", "Requests waiting to be processed")
        self.g_kv_usage = gauge("vllm:kv_cache_usage_perc", "KV-cache usage, 1 = 100%")
        self.c_success = Counter("vllm:request_success", "Finished requests",
                                 [*names, "finished_reason"], registry=reg).labels(
                                     **self.labels, finished_reason="length")
        self.c_prompt = counter("vllm:prompt_tokens", "Prefill tokens processed")
        self.c_generation = counter("vllm:generation_tokens", "Generation tokens processed")
        self.c_expired = counter("vllm:nixl_num_kv_expired_reqs", "KV leases expired unread")
        self.c_failed = counter("vllm:nixl_num_failed_transfers", "Failed KV transfers")

        self.h_ttft = histogram("vllm:time_to_first_token_seconds", "TTFT", LATENCY_BUCKETS)
        self.h_itl = histogram("vllm:inter_token_latency_seconds", "ITL", LATENCY_BUCKETS)
        self.h_e2e = histogram("vllm:e2e_request_latency_seconds", "E2E latency", LATENCY_BUCKETS)
        self.h_queue = histogram("vllm:request_queue_time_seconds", "Queue time", LATENCY_BUCKETS)
        self.h_prefill = histogram("vllm:request_prefill_time_seconds", "Prefill phase",
                                   LATENCY_BUCKETS)
        self.h_decode = histogram("vllm:request_decode_time_seconds", "Decode phase",
                                  LATENCY_BUCKETS)
        self.h_prompt_len = histogram("vllm:request_prompt_tokens", "Prompt tokens per request",
                                      TOKEN_BUCKETS)
        self.h_gen_len = histogram("vllm:request_generation_tokens",
                                   "Generation tokens per request", TOKEN_BUCKETS)
        self.h_xfer_time = histogram("vllm:nixl_xfer_time_seconds", "KV transfer time",
                                     NIXL_TIME_BUCKETS)
        self.h_xfer_bytes = histogram("vllm:nixl_bytes_transferred", "KV bytes per transfer",
                                      NIXL_BYTES_BUCKETS)

        self.slots = asyncio.Semaphore(cfg.max_num_seqs)
        self.running = 0
        self.waiting = 0
        self.active_tokens = 0
        self.leases: dict[str, tuple[float, int]] = {}  # lease id -> (expiry, prompt tokens)
        self.client = httpx.AsyncClient(timeout=30.0)

    # --- KV leases (prefill side) -------------------------------------------------------

    def _reap_leases(self) -> None:
        now = time.monotonic()
        for lease_id, (expiry, _) in list(self.leases.items()):
            if expiry < now:
                del self.leases[lease_id]
                self.c_expired.inc()

    def _grant_lease(self, prompt_tokens: int) -> dict[str, Any]:
        lease_id = uuid.uuid4().hex
        self.leases[lease_id] = (time.monotonic() + self.cfg.kv_lease_s, prompt_tokens)
        n_blocks = math.ceil(prompt_tokens / self.cfg.block_size)
        return {
            "do_remote_prefill": True,
            "do_remote_decode": False,
            "remote_engine_id": self.cfg.engine_id,
            "remote_block_ids": [list(range(n_blocks))],  # one list per KV cache group
            "remote_host": self.cfg.advertise_host,
            "remote_port": self.cfg.port,
            "remote_request_id": lease_id,
            "tp_size": 1,
        }

    def consume_lease(self, lease_id: str) -> int | None:
        self._reap_leases()
        lease = self.leases.pop(lease_id, None)
        return None if lease is None else lease[1]

    # --- KV pull (decode side) ----------------------------------------------------------

    async def _pull_kv(self, kv: dict[str, Any], prompt_tokens: int) -> None:
        if not kv.get("remote_engine_id") or kv.get("remote_block_ids") is None:
            raise HTTPException(400, "kv_transfer_params missing remote engine/blocks")
        url = f"http://{kv['remote_host']}:{kv['remote_port']}/mock/kv_read"
        start = time.perf_counter()
        try:
            resp = await self.client.post(url, json={"lease_id": kv.get("remote_request_id")})
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            self.c_failed.inc()
            raise HTTPException(500, f"KV load failed: {exc}") from exc
        # vLLM moves whole KV blocks (Phase 1: bytes = blocks x block_size x bytes/token)
        n_blocks = math.ceil(prompt_tokens / self.cfg.block_size)
        bytes_total = n_blocks * self.cfg.block_size * self.cfg.kv_bytes_per_token
        await asyncio.sleep(bytes_total * 8 / (self.cfg.kv_bandwidth_gbps * 1e9))
        self.h_xfer_time.observe(time.perf_counter() - start)
        self.h_xfer_bytes.observe(bytes_total)

    # --- Generation ---------------------------------------------------------------------

    def kv_usage(self) -> float:
        leased = sum(tokens for _, tokens in self.leases.values())
        return min(1.0, (self.active_tokens + leased) / self.cfg.kv_capacity_tokens)

    def validate(self, body: dict[str, Any]) -> None:
        kv = body.get("kv_transfer_params") or {}
        if kv.get("do_remote_decode") and self.cfg.role == "decode":
            raise HTTPException(400, "decode-only instance cannot serve a prefill request")
        if kv.get("do_remote_prefill") and self.cfg.role == "prefill":
            raise HTTPException(400, "prefill-only instance cannot load remote KV")

    async def generate(self, body: dict[str, Any], prompt: Any, out: dict) -> AsyncIterator[str]:
        """Yield output tokens; fills ``out`` with usage and kv_transfer_params when done."""
        kv = body.get("kv_transfer_params") or {}
        remote_decode = bool(kv.get("do_remote_decode"))
        n_prompt = count_tokens(prompt)
        max_tokens = 1 if remote_decode else int(body.get("max_tokens") or 16)

        arrival = time.perf_counter()
        self.waiting += 1
        async with self.slots:
            self.waiting -= 1
            self.running += 1
            self.active_tokens += n_prompt + max_tokens
            scheduled = time.perf_counter()
            self.h_queue.observe(scheduled - arrival)
            try:
                if kv.get("do_remote_prefill"):
                    await self._pull_kv(kv, n_prompt)
                else:
                    await asyncio.sleep(self.cfg.prefill_ms_per_token * n_prompt / 1000)
                last = first = time.perf_counter()
                self.h_ttft.observe(first - arrival)
                self.h_prefill.observe(first - scheduled)
                for i, token in enumerate(output_tokens(prompt, max_tokens, self.cfg.flip_from)):
                    if i:
                        await asyncio.sleep(self.cfg.decode_ms_per_token / 1000)
                        now = time.perf_counter()
                        self.h_itl.observe(now - last)
                        last = now
                    yield token
            finally:
                self.running -= 1
                self.active_tokens -= n_prompt + max_tokens

        done = time.perf_counter()
        self.h_decode.observe(done - first)
        self.h_e2e.observe(done - arrival)
        self.h_prompt_len.observe(n_prompt)
        self.h_gen_len.observe(max_tokens)
        self.c_success.inc()
        self.c_prompt.inc(n_prompt)
        self.c_generation.inc(max_tokens)
        out["usage"] = {
            "prompt_tokens": n_prompt,
            "completion_tokens": max_tokens,
            "total_tokens": n_prompt + max_tokens,
        }
        if remote_decode:
            out["kv_transfer_params"] = self._grant_lease(n_prompt)

    def metrics(self) -> bytes:
        self._reap_leases()
        self.g_running.set(self.running)
        self.g_waiting.set(self.waiting)
        self.g_kv_usage.set(self.kv_usage())
        return generate_latest(self.registry)


def _chat_prompt(body: dict[str, Any]) -> str:
    return "\n".join(f"{m['role']}: {m['content']}" for m in body.get("messages", []))


def create_app(cfg: MockConfig) -> FastAPI:
    app = FastAPI(title=f"mock-vllm ({cfg.role})")
    engine = MockEngine(cfg)
    app.state.engine = engine

    async def respond(request: Request, chat: bool) -> Response:
        body = await request.json()
        engine.validate(body)
        prompt = _chat_prompt(body) if chat else body.get("prompt", "")
        rid = request.headers.get("X-Request-Id", uuid.uuid4().hex)
        created = int(time.time())
        obj = "chat.completion" if chat else "text_completion"

        def choice(text: str, finish: str | None) -> dict[str, Any]:
            if chat:
                return {"index": 0, "message": {"role": "assistant", "content": text},
                        "finish_reason": finish}
            return {"index": 0, "text": text, "logprobs": None, "finish_reason": finish}

        out: dict[str, Any] = {}
        if body.get("stream"):
            include_usage = (body.get("stream_options") or {}).get("include_usage")

            async def sse() -> AsyncIterator[bytes]:
                head = {"id": rid, "object": obj + ".chunk" if chat else obj,
                        "created": created, "model": cfg.model}
                async for token in engine.generate(body, prompt, out):
                    delta = ({"index": 0, "delta": {"content": token}, "finish_reason": None}
                             if chat else choice(token, None))
                    yield f"data: {json.dumps({**head, 'choices': [delta]})}\n\n".encode()
                if include_usage:
                    final = {**head, "choices": [], "usage": out["usage"]}
                    yield f"data: {json.dumps(final)}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        tokens = [t async for t in engine.generate(body, prompt, out)]
        first = choice("".join(tokens), "length")
        if not chat and body.get("logprobs") is not None:
            first["logprobs"] = completion_logprobs(
                prompt, tokens, int(body["logprobs"]), bool(body.get("return_tokens_as_token_ids")))
        payload = {"id": rid, "object": obj, "created": created, "model": cfg.model,
                   "choices": [first], **out}
        return Response(json.dumps(payload), media_type="application/json")

    @app.post("/v1/completions")
    async def completions(request: Request) -> Response:
        return await respond(request, chat=False)

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        return await respond(request, chat=True)

    @app.post("/mock/kv_read")
    async def kv_read(request: Request) -> dict[str, Any]:
        lease_id = (await request.json()).get("lease_id")
        tokens = engine.consume_lease(lease_id) if lease_id else None
        if tokens is None:
            raise HTTPException(404, "unknown or expired KV lease")
        return {"tokens": tokens}

    @app.get("/health")
    async def health() -> Response:
        return Response(status_code=200)

    @app.post("/reset_prefix_cache")
    async def reset_prefix_cache() -> Response:
        return Response(status_code=200)  # the mock has no prefix cache

    @app.get("/v1/models")
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": cfg.model, "object": "model"}]}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(engine.metrics(), media_type=CONTENT_TYPE_LATEST)

    return app


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-mock", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    defaults = MockConfig()
    for name, value in vars(defaults).items():
        parser.add_argument(f"--{name.replace('_', '-')}", type=type(value), default=value)
    args = parser.parse_args(argv)
    cfg = MockConfig(**{k: v for k, v in vars(args).items() if k != "host"})
    uvicorn.run(create_app(cfg), host=args.host, port=cfg.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
