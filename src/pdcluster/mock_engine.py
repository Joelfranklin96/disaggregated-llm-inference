"""Mock vLLM OpenAI server speaking the NixlConnector P/D protocol, for GPU-free testing.

Latencies are linear knobs, not a performance model of vLLM; they exist so routing, launcher
and harness logic can be exercised locally. Completions are a deterministic function of the
prompt, so aggregated and disaggregated paths must return identical text.

KV "transfer" is emulated over HTTP: the decode instance calls the prefill instance's
``/mock/kv_read`` (advertised via ``remote_host``/``remote_port``) to consume the KV lease,
then sleeps for prompt_tokens * kv_bytes_per_token / bandwidth.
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
    generate_latest,
)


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


class MockEngine:
    def __init__(self, cfg: MockConfig):
        self.cfg = cfg
        self.registry = CollectorRegistry()
        labels = ["model_name"]

        def gauge(name: str, doc: str) -> Gauge:
            return Gauge(name, doc, labels, registry=self.registry)

        def counter(name: str, doc: str) -> Counter:
            return Counter(name, doc, labels, registry=self.registry)

        self.g_running = gauge("vllm:num_requests_running", "Requests in model execution")
        self.g_waiting = gauge("vllm:num_requests_waiting", "Requests waiting to be processed")
        self.g_kv_usage = gauge("vllm:kv_cache_usage_perc", "KV-cache usage, 1 = 100%")
        self.c_success = counter("vllm:request_success", "Finished requests")
        self.c_prompt = counter("vllm:prompt_tokens", "Prefill tokens processed")
        self.c_generation = counter("vllm:generation_tokens", "Generation tokens processed")
        self.c_expired = counter("vllm:nixl_num_kv_expired_reqs", "KV leases expired unread")
        self.c_failed = counter("vllm:nixl_num_failed_transfers", "Failed KV transfers")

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
                self.c_expired.labels(self.cfg.model).inc()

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
        try:
            resp = await self.client.post(url, json={"lease_id": kv.get("remote_request_id")})
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            self.c_failed.labels(self.cfg.model).inc()
            raise HTTPException(500, f"KV load failed: {exc}") from exc
        bytes_total = prompt_tokens * self.cfg.kv_bytes_per_token
        await asyncio.sleep(bytes_total * 8 / (self.cfg.kv_bandwidth_gbps * 1e9))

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

        self.waiting += 1
        async with self.slots:
            self.waiting -= 1
            self.running += 1
            self.active_tokens += n_prompt + max_tokens
            try:
                if kv.get("do_remote_prefill"):
                    await self._pull_kv(kv, n_prompt)
                else:
                    await asyncio.sleep(self.cfg.prefill_ms_per_token * n_prompt / 1000)
                for i, token in enumerate(deterministic_tokens(prompt, max_tokens)):
                    if i:
                        await asyncio.sleep(self.cfg.decode_ms_per_token / 1000)
                    yield token
            finally:
                self.running -= 1
                self.active_tokens -= n_prompt + max_tokens

        self.c_success.labels(self.cfg.model).inc()
        self.c_prompt.labels(self.cfg.model).inc(n_prompt)
        self.c_generation.labels(self.cfg.model).inc(max_tokens)
        out["usage"] = {
            "prompt_tokens": n_prompt,
            "completion_tokens": max_tokens,
            "total_tokens": n_prompt + max_tokens,
        }
        if remote_decode:
            out["kv_transfer_params"] = self._grant_lease(n_prompt)

    def metrics(self) -> bytes:
        self._reap_leases()
        model = self.cfg.model
        self.g_running.labels(model).set(self.running)
        self.g_waiting.labels(model).set(self.waiting)
        self.g_kv_usage.labels(model).set(self.kv_usage())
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
            async def sse() -> AsyncIterator[bytes]:
                async for token in engine.generate(body, prompt, out):
                    delta = ({"index": 0, "delta": {"content": token}, "finish_reason": None}
                             if chat else choice(token, None))
                    chunk = {"id": rid, "object": obj + ".chunk" if chat else obj,
                             "created": created, "model": cfg.model, "choices": [delta]}
                    yield f"data: {json.dumps(chunk)}\n\n".encode()
                yield b"data: [DONE]\n\n"

            return StreamingResponse(sse(), media_type="text/event-stream")

        tokens = [t async for t in engine.generate(body, prompt, out)]
        payload = {"id": rid, "object": obj, "created": created, "model": cfg.model,
                   "choices": [choice("".join(tokens), "length")], **out}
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
