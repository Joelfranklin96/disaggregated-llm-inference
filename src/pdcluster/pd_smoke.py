"""P/D smoke test and output-equivalence checks (greedy decoding, one request at a time).

P/D mode (default), per prompt:
  1. reference: plain request to the reference instance (default: the prefill instance,
     which serves normal requests too),
  2. prefill: max_tokens=1 with do_remote_decode, must return kv_transfer_params,
  3. decode: original request plus those kv_transfer_params.
With --reset-cache, both prefix caches are cleared after the reference request, so the
disaggregated path prefills from scratch instead of reusing the reference's cached KV.

Compare mode (--a/--b): the same prompts to any two OpenAI endpoints, e.g. aggregated engines
on two GPUs. --a-report takes side A from an earlier compare report instead of a live
endpoint (e.g. an engine's idle outputs, compared with the same engine under load).

With --logprobs N, each request asks for the top-N logprobs (keyed by token id). Where the
two sides first choose different tokens, the report gives side A's (the reference's) margin
between its top-1 and top-2 logprob, and whether side B chose side A's runner-up: small
margins point to near-tie flips, large ones to a KV or protocol bug.

Exit code is non-zero if any request fails, or 2 on mismatch with --require-match.
`--summarize REPORT...` (as the only option) tabulates finished reports.

    pdcluster-smoke --topology configs/topologies/2gpu_1p1d.yaml --require-match
    pdcluster-smoke --prefill http://127.0.0.1:8100 --decode http://127.0.0.1:8200 --model M \
        --sharegpt data/ShareGPT_V3_unfiltered_cleaned_split.json --num-prompts 32
    pdcluster-smoke --a http://127.0.0.1:8300 --b http://127.0.0.1:8301 --model M \
        --sharegpt data/ShareGPT_V3_unfiltered_cleaned_split.json --logprobs 2 --out c1.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from pdcluster.protocol import completion_text, decode_body, prefill_body
from pdcluster.topology import load_topology

DEFAULT_PROMPTS = [
    "The capital of France is",
    "Explain in one sentence what a KV cache is in transformer inference.",
    "List three prime numbers greater than 100:",
    # ~1k tokens so the transfer spans many KV blocks
    "Summarize the following text. " + " ".join(
        f"Sentence {i} describes disaggregated prefill and decode serving." for i in range(120)
    ),
]


def count_block_ids(ids: Any) -> int:
    """vLLM nests block ids per KV cache group ([[...]]), so count the leaves."""
    if isinstance(ids, (list, tuple)):
        return sum(count_block_ids(i) for i in ids)
    return 0 if ids is None else 1


def sharegpt_prompts(path: str | Path, n: int, max_chars: int = 4000) -> list[str]:
    """First user turns of the first ``n`` ShareGPT conversations that fit ``max_chars``."""
    prompts = []
    for conv in json.loads(Path(path).read_text()):
        turns = conv.get("conversations") or []
        if turns and turns[0].get("from") == "human":
            text = turns[0].get("value", "").strip()
            if 20 <= len(text) <= max_chars:
                prompts.append(text)
                if len(prompts) == n:
                    break
    return prompts


def prompt_id(prompt: str) -> str:
    return hashlib.sha256(prompt.encode()).hexdigest()[:16]


def first_divergence(a: str, b: str) -> int | None:
    """Index of the first differing character, or None if the strings are equal."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):  # lengths may differ
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def token_divergence(a: dict[str, Any], b: dict[str, Any]) -> dict[str, Any] | None:
    """Where two outputs first choose different tokens, with each side's top-1/top-2 margin.

    ``a`` and ``b`` hold ``tokens`` and ``top_logprobs`` as returned by /v1/completions.
    None without logprobs; ``{"index": None}`` if the token sequences are equal.
    """
    ta, tb = a.get("tokens"), b.get("tokens")
    if ta is None or tb is None:
        return None
    k = next((i for i, (x, y) in enumerate(zip(ta, tb, strict=False)) if x != y), None)
    if k is None:
        if len(ta) == len(tb):
            return {"index": None}
        k = min(len(ta), len(tb))  # one side stopped early (e.g. end of sequence)

    def ranked(side: dict[str, Any]) -> list[tuple[str, float]]:
        tops = side.get("top_logprobs") or []
        top = tops[k] if k < len(tops) and tops[k] else {}
        return sorted(top.items(), key=lambda kv: -kv[1])

    ra, rb = ranked(a), ranked(b)
    b_token = tb[k] if k < len(tb) else None
    return {
        "index": k,
        "a_token": ta[k] if k < len(ta) else None,
        "b_token": b_token,
        "margin_a": ra[0][1] - ra[1][1] if len(ra) >= 2 else None,
        "margin_b": rb[0][1] - rb[1][1] if len(rb) >= 2 else None,
        "b_rank_in_a": next((r + 1 for r, (t, _) in enumerate(ra) if t == b_token), None),
    }


def margin_summary(divergences: list[dict[str, Any] | None]) -> dict[str, Any]:
    """Side A's top-1/top-2 logprob margins (nats) at the first differing token."""
    diverged = [d for d in divergences if d and d.get("index") is not None]
    margins = sorted(d["margin_a"] for d in diverged if d.get("margin_a") is not None)
    return {
        "diverged": len(diverged),
        "margins_a": [round(m, 4) for m in margins],
        "median_margin_a": statistics.median(margins) if margins else None,
        "max_margin_a": max(margins) if margins else None,
        "b_chose_a_runner_up": sum(1 for d in diverged if d.get("b_rank_in_a") == 2),
    }


def reset_prefix_cache(client: httpx.Client, urls: list[str]) -> None:
    for url in urls:
        resp = client.post(f"{url}/reset_prefix_cache")
        if resp.status_code != 200:
            raise SystemExit(f"{url}/reset_prefix_cache returned {resp.status_code} "
                             "(vLLM needs VLLM_SERVER_DEV_MODE=1)")


def _post(client: httpx.Client, url: str, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
    start = time.perf_counter()
    resp = client.post(url, json=body)
    elapsed = time.perf_counter() - start
    resp.raise_for_status()
    return resp.json(), elapsed


def greedy_request(model: str, prompt: str, max_tokens: int, logprobs: int) -> dict[str, Any]:
    request: dict[str, Any] = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
                               "temperature": 0.0, "seed": 0}
    if logprobs:
        # token ids, not decoded strings: distinct tokens can decode to the same text
        request.update(logprobs=logprobs, return_tokens_as_token_ids=True)
    return request


def token_logprobs(response: dict[str, Any]) -> dict[str, Any] | None:
    lp = response["choices"][0].get("logprobs")
    return None if not lp else {"tokens": lp["tokens"], "top_logprobs": lp["top_logprobs"]}


def run_smoke(
    prefill_url: str,
    decode_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    reference_url: str | None,
    timeout: float = 300.0,
    reset_cache: bool = False,
    logprobs: int = 0,
) -> dict[str, Any]:
    results = []
    with httpx.Client(timeout=timeout) as client:
        for prompt in prompts:
            request = greedy_request(model, prompt, max_tokens, logprobs)
            row: dict[str, Any] = {"prompt_chars": len(prompt), "prompt_id": prompt_id(prompt)}
            try:
                if reference_url:
                    ref, row["reference_s"] = _post(
                        client, f"{reference_url}/v1/completions", request)
                    row["reference_text"] = completion_text(ref)
                    row["reference_logprobs"] = token_logprobs(ref)
                if reset_cache:
                    reset_prefix_cache(client, [prefill_url, decode_url])

                p_resp, row["prefill_s"] = _post(
                    client, f"{prefill_url}/v1/completions", prefill_body(request))
                kv = p_resp.get("kv_transfer_params")
                row["kv_transfer_params_ok"] = bool(kv and kv.get("remote_block_ids") is not None)
                row["num_kv_blocks"] = count_block_ids(kv.get("remote_block_ids")) if kv else 0
                row["prompt_tokens"] = p_resp.get("usage", {}).get("prompt_tokens")

                d_resp, row["decode_s"] = _post(
                    client, f"{decode_url}/v1/completions", decode_body(request, p_resp))
                row["pd_text"] = completion_text(d_resp)
                row["pd_logprobs"] = token_logprobs(d_resp)
                row["ok"] = row["kv_transfer_params_ok"]
                if reference_url:
                    row["match"] = row["pd_text"] == row["reference_text"]
                    row["first_divergence"] = first_divergence(row["pd_text"],
                                                               row["reference_text"])
                    if logprobs:
                        row["divergence"] = token_divergence(row["reference_logprobs"] or {},
                                                             row["pd_logprobs"] or {})
            except httpx.HTTPError as exc:
                row["ok"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            results.append(row)

    ok = [r for r in results if r["ok"]]
    summary = {
        "num_prompts": len(results),
        "num_ok": len(ok),
        "num_match": sum(1 for r in results if r.get("match")),
        "reference": reference_url,
        "max_tokens": max_tokens,
        "reset_cache": reset_cache,
        "logprobs": logprobs,
        "mean_prefill_s": sum(r["prefill_s"] for r in ok) / len(ok) if ok else None,
        "mean_decode_s": sum(r["decode_s"] for r in ok) / len(ok) if ok else None,
    }
    if logprobs and reference_url:
        summary["margins"] = margin_summary([r.get("divergence") for r in results])
    return {"summary": summary, "results": results}


def load_side(report_path: str | Path, prompts: list[str]) -> list[dict[str, Any]]:
    """Side A of an earlier compare report, checked to be for the same prompts."""
    rows = json.loads(Path(report_path).read_text())["results"]
    if [r["prompt_id"] for r in rows] != [prompt_id(p) for p in prompts]:
        raise SystemExit(f"{report_path} was made with different prompts")
    return [r["a"] for r in rows]


def run_compare(
    a_url: str | None,
    b_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    timeout: float = 300.0,
    reset_cache: bool = False,
    logprobs: int = 0,
    a_saved: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Send each prompt to A, then B (A comes from ``a_saved`` when given) and compare."""
    if (a_url is None) == (a_saved is None):
        raise ValueError("give exactly one of a_url and a_saved")
    live = [u for u in (a_url, b_url) if u]
    results = []
    with httpx.Client(timeout=timeout) as client:
        for i, prompt in enumerate(prompts):
            request = greedy_request(model, prompt, max_tokens, logprobs)
            row: dict[str, Any] = {"prompt_chars": len(prompt), "prompt_id": prompt_id(prompt)}
            try:
                sides = {}
                for name, url in (("a", a_url), ("b", b_url)):
                    if url is None:
                        assert a_saved is not None
                        sides[name] = a_saved[i]
                        continue
                    if reset_cache:
                        reset_prefix_cache(client, live)
                    resp, elapsed = _post(client, f"{url}/v1/completions", request)
                    sides[name] = {"text": completion_text(resp), "s": elapsed,
                                   **(token_logprobs(resp) or {})}
                row.update(sides)
                row["ok"] = sides["a"].get("text") is not None
                row["match"] = sides["a"]["text"] == sides["b"]["text"]
                row["first_divergence"] = first_divergence(sides["a"]["text"],
                                                           sides["b"]["text"])
                if logprobs:
                    row["divergence"] = token_divergence(sides["a"], sides["b"])
            except httpx.HTTPError as exc:
                row["ok"] = False
                row["error"] = f"{type(exc).__name__}: {exc}"
            results.append(row)

    summary: dict[str, Any] = {
        "num_prompts": len(results),
        "num_ok": sum(1 for r in results if r["ok"]),
        "num_match": sum(1 for r in results if r.get("match")),
        "a": a_url or "saved",
        "b": b_url,
        "max_tokens": max_tokens,
        "reset_cache": reset_cache,
        "logprobs": logprobs,
    }
    if logprobs:
        summary["margins"] = margin_summary([r.get("divergence") for r in results])
    return {"summary": summary, "results": results}


def summary_table(paths: list[str]) -> str:
    """One line per report: matches, divergences, side A's margins at the first divergence."""
    head = ["report", "match", "diverged", "median margin", "max margin", "B = A's runner-up"]
    rows = [head]
    for path in paths:
        s = json.loads(Path(path).read_text())["summary"]
        m = s.get("margins") or {}
        med, top = (("-" if m.get(k) is None else f"{m[k]:.3f}")
                    for k in ("median_margin_a", "max_margin_a"))
        rows.append([path, f"{s['num_match']}/{s['num_prompts']}", str(m.get("diverged", "-")),
                     med, top, str(m.get("b_chose_a_runner_up", "-"))])
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    lines = ["  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                       for i, (c, w) in enumerate(zip(r, widths, strict=True))) for r in rows]
    return "\n".join(lines) + "\nmargins: side A's top-1 minus top-2 logprob (nats) at the first " \
        "differing token\n"


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]
    if argv[:1] == ["--summarize"]:
        print(summary_table(argv[1:]), end="")
        return 0
    parser = argparse.ArgumentParser(prog="pdcluster-smoke", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topology", help="take --prefill/--decode/--model from a topology "
                        "(its first prefill and decode instances)")
    parser.add_argument("--prefill", help="prefill base URL")
    parser.add_argument("--decode", help="decode base URL")
    parser.add_argument("--reference", help="aggregated reference base URL (default: --prefill)")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--a", help="compare mode: side A base URL")
    parser.add_argument("--a-report", help="compare mode: side A from this earlier report")
    parser.add_argument("--b", help="compare mode: side B base URL")
    parser.add_argument("--model", help="model name (default with --topology: its model)")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--logprobs", type=int, default=0,
                        help="request the top-N logprobs and report margins at divergence")
    parser.add_argument("--sharegpt", help="ShareGPT JSON file: use its first user turns")
    parser.add_argument("--num-prompts", type=int, default=32, help="with --sharegpt")
    parser.add_argument("--reset-cache", action="store_true",
                        help="clear prefix caches before each P/D (or compare) request")
    parser.add_argument("--require-match", action="store_true")
    parser.add_argument("--out", help="write JSON report here")
    args = parser.parse_args(argv)

    prompts = (sharegpt_prompts(args.sharegpt, args.num_prompts) if args.sharegpt
               else DEFAULT_PROMPTS)
    compare = bool(args.a or args.a_report or args.b)
    if compare:
        if not (bool(args.a) != bool(args.a_report) and args.b and args.model):
            parser.error("compare mode needs --b, --model and one of --a / --a-report")
        saved = load_side(args.a_report, prompts) if args.a_report else None
        report = run_compare(args.a, args.b, args.model, prompts, args.max_tokens,
                             reset_cache=args.reset_cache, logprobs=args.logprobs,
                             a_saved=saved)
        if args.a_report:
            report["summary"]["a"] = f"saved:{args.a_report}"
        reference: str | None = "a"
    else:
        if args.topology:
            topo = load_topology(args.topology, model=args.model)
            args.prefill = args.prefill or topo.base_url(topo.by_role("prefill")[0])
            args.decode = args.decode or topo.base_url(topo.by_role("decode")[0])
            args.model = topo.model
        if not (args.prefill and args.decode and args.model):
            parser.error("give --topology, or --prefill, --decode and --model")
        reference = None if args.no_reference else (args.reference or args.prefill)
        report = run_smoke(args.prefill, args.decode, args.model, prompts, args.max_tokens,
                           reference, reset_cache=args.reset_cache, logprobs=args.logprobs)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    s = report["summary"]
    print(json.dumps({k: v for k, v in s.items() if k != "margins"}, indent=2))
    if "margins" in s:
        m = s["margins"]
        print(f"first differing token: {m['diverged']} prompts; side A top-1 minus top-2 "
              f"logprob margins (nats): {m['margins_a']}; B chose A's runner-up "
              f"{m['b_chose_a_runner_up']}/{m['diverged']}")

    if s["num_ok"] != s["num_prompts"]:
        return 1
    if args.require_match and reference and s["num_match"] != s["num_prompts"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
