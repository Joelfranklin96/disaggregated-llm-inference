"""P/D smoke test: prefill -> decode via kv_transfer_params, checked against aggregated output.

For each prompt (greedy decoding):
  1. reference: plain request to the reference instance (default: the prefill instance,
     which serves normal requests too),
  2. prefill: max_tokens=1 with do_remote_decode, must return kv_transfer_params,
  3. decode: original request plus those kv_transfer_params.
Exit code is non-zero if any P/D request fails, or on mismatch with --require-match.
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
        "mean_prefill_s": sum(r["prefill_s"] for r in ok) / len(ok) if ok else None,
        "mean_decode_s": sum(r["decode_s"] for r in ok) / len(ok) if ok else None,
    }
    return {"summary": summary, "results": results}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-smoke", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prefill", required=True, help="prefill base URL")
    parser.add_argument("--decode", required=True, help="decode base URL")
    parser.add_argument("--reference", help="aggregated reference base URL (default: --prefill)")
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--require-match", action="store_true")
    parser.add_argument("--out", help="write JSON report here")
    args = parser.parse_args(argv)

    reference = None if args.no_reference else (args.reference or args.prefill)
    report = run_smoke(args.prefill, args.decode, args.model, DEFAULT_PROMPTS,
                       args.max_tokens, reference)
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
