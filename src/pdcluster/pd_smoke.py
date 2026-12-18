"""P/D smoke test: prefill -> decode via kv_transfer_params, checked against aggregated output.

For each prompt (greedy decoding, one request at a time):
  1. reference: plain request to the reference instance (default: the prefill instance,
     which serves normal requests too),
  2. prefill: max_tokens=1 with do_remote_decode, must return kv_transfer_params,
  3. decode: original request plus those kv_transfer_params.
With --reset-cache, both prefix caches are cleared after the reference request, so the
disaggregated path prefills from scratch instead of reusing the reference's cached KV.
Exit code is non-zero if any P/D request fails, or on mismatch with --require-match.

    pdcluster-smoke --topology configs/topologies/2gpu_1p1d.yaml --require-match
    pdcluster-smoke --prefill http://127.0.0.1:8100 --decode http://127.0.0.1:8200 --model M \
        --sharegpt data/ShareGPT_V3_unfiltered_cleaned_split.json --num-prompts 32
"""

from __future__ import annotations

import argparse
import json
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


def first_divergence(a: str, b: str) -> int | None:
    """Index of the first differing character, or None if the strings are equal."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):  # lengths may differ
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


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


def run_smoke(
    prefill_url: str,
    decode_url: str,
    model: str,
    prompts: list[str],
    max_tokens: int,
    reference_url: str | None,
    timeout: float = 300.0,
    reset_cache: bool = False,
) -> dict[str, Any]:
    results = []
    with httpx.Client(timeout=timeout) as client:
        for prompt in prompts:
            request = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
                       "temperature": 0.0, "seed": 0}
            row: dict[str, Any] = {"prompt_chars": len(prompt)}
            try:
                if reference_url:
                    ref, row["reference_s"] = _post(
                        client, f"{reference_url}/v1/completions", request)
                    row["reference_text"] = completion_text(ref)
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
                row["ok"] = row["kv_transfer_params_ok"]
                if reference_url:
                    row["match"] = row["pd_text"] == row["reference_text"]
                    row["first_divergence"] = first_divergence(row["pd_text"],
                                                               row["reference_text"])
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
        "mean_prefill_s": sum(r["prefill_s"] for r in ok) / len(ok) if ok else None,
        "mean_decode_s": sum(r["decode_s"] for r in ok) / len(ok) if ok else None,
    }
    return {"summary": summary, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-smoke", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--topology", help="take --prefill/--decode/--model from a topology "
                        "(its first prefill and decode instances)")
    parser.add_argument("--prefill", help="prefill base URL")
    parser.add_argument("--decode", help="decode base URL")
    parser.add_argument("--reference", help="aggregated reference base URL (default: --prefill)")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--model", help="model name (default with --topology: its model)")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--sharegpt", help="ShareGPT JSON file: use its first user turns")
    parser.add_argument("--num-prompts", type=int, default=32, help="with --sharegpt")
    parser.add_argument("--reset-cache", action="store_true",
                        help="clear both prefix caches after each reference request")
    parser.add_argument("--require-match", action="store_true")
    parser.add_argument("--out", help="write JSON report here")
    args = parser.parse_args(argv)

    if args.topology:
        topo = load_topology(args.topology, model=args.model)
        args.prefill = args.prefill or topo.base_url(topo.by_role("prefill")[0])
        args.decode = args.decode or topo.base_url(topo.by_role("decode")[0])
        args.model = topo.model
    if not (args.prefill and args.decode and args.model):
        parser.error("give --topology, or --prefill, --decode and --model")

    prompts = (sharegpt_prompts(args.sharegpt, args.num_prompts) if args.sharegpt
               else DEFAULT_PROMPTS)
    reference = None if args.no_reference else (args.reference or args.prefill)
    report = run_smoke(args.prefill, args.decode, args.model, prompts,
                       args.max_tokens, reference, reset_cache=args.reset_cache)
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text)
    print(json.dumps(report["summary"], indent=2))

    s = report["summary"]
    if s["num_ok"] != s["num_prompts"]:
        return 1
    if args.require_match and reference and s["num_match"] != s["num_prompts"]:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
