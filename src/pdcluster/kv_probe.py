"""KV transfer cost vs prompt length, measured one request at a time.

For each prompt length and repeat, a prompt of random token ids (so no two requests share a
cached prefix) is sent twice:
  1. aggregated: a normal request to the prefill instance (it serves those too),
  2. disaggregated: prefill -> decode with kv_transfer_params, as the router does.
Both prefix caches are cleared before each. With a single request in flight, the change in an
engine's histogram sums is that request's exact value: NIXL transfer time and bytes on the
decode side, prefill time and TTFT on each engine.

`analyze` turns the rows into the cost model:
  - transfer time = fixed latency + bytes / bandwidth (least-squares fit),
  - the KV block size, inferred from the bytes moved per prompt length,
  - per length: the TTFT that disaggregation adds over aggregated serving, against the
    prefill time it moves off the decode GPU. The break-even length is the shortest prompt
    whose prefill time is at least the added TTFT; the bandwidth at which transfer would be
    as fast as recomputing the prefill is reported too.

    pdcluster-kvprobe run configs/topologies/2gpu_1p1d.yaml --out runs/x/kv_probe.json
    pdcluster-kvprobe analyze runs/phase3-SESSION          # every kv_probe.json below
    VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.kv_probe plot runs/x
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from pdcluster import metrics
from pdcluster.bench import revision
from pdcluster.pd_smoke import count_block_ids, reset_prefix_cache
from pdcluster.protocol import completion_text, decode_body, prefill_body
from pdcluster.topology import load_topology

# Lengths that are not multiples of 32 or 64 (100, 600) make the block size identifiable.
DEFAULT_LENGTHS = [64, 100, 256, 600, 1024, 2048, 4096, 8000]
BLOCK_CANDIDATES = (16, 32, 64, 128, 256)
TOKEN_ID_RANGE = (1000, 100_000)  # inside Llama 3's vocabulary, below its special tokens

HISTOGRAM_FIELDS = {
    "ttft_s": "vllm:time_to_first_token_seconds",
    "queue_s": "vllm:request_queue_time_seconds",
    "prefill_s": "vllm:request_prefill_time_seconds",
    "decode_s": "vllm:request_decode_time_seconds",
    "e2e_s": "vllm:e2e_request_latency_seconds",
    "xfer_s": "vllm:nixl_xfer_time_seconds",
    "kv_bytes": "vllm:nixl_bytes_transferred",
}
FINISHED = "vllm:e2e_request_latency_seconds"
TRANSFERRED = "vllm:nixl_xfer_time_seconds"
BUFFER_LABELS = {"cuda": "KV via GPU memory", "cpu": "KV via host memory"}
# One hue per KV path, as in the goodput plots (orange: GPU memory, green: host memory),
# darker for the first model plotted
BUFFER_COLORS = {"cuda": ("#c05a1c", "#f0a868"), "cpu": ("#2f7d3a", "#8cc68f")}
SERIES_MARKERS = ["o", "s", "^", "D", "v", "P"]


def _hist(delta: metrics.Snapshot, name: str, field: str) -> float | None:
    hists = metrics.select(delta["histograms"], name)
    return sum(h[field] for h in hists) if hists else None


def engine_view(delta: metrics.Snapshot) -> dict[str, float]:
    """One request's engine-side numbers from a before/after delta."""
    out = {key: _hist(delta, name, "sum") for key, name in HISTOGRAM_FIELDS.items()}
    out["xfers"] = _hist(delta, TRANSFERRED, "count")
    hits = metrics.select(delta["counters"], "vllm:prefix_cache_hits_total")
    out["prefix_cache_hits"] = sum(hits) if hits else None
    return {k: v for k, v in out.items() if v is not None}


def settle(client: httpx.Client, url: str, before: str, names: list[str],
           timeout: float = 5.0) -> metrics.Snapshot:
    """Delta since ``before`` once every histogram in ``names`` has a new observation.

    vLLM updates its metrics from the engine's output loop, which can lag the HTTP response.
    """
    snap = metrics.parse(before)
    deadline = time.monotonic() + timeout
    while True:
        delta = metrics.diff(snap, metrics.parse(client.get(f"{url}/metrics").text))
        if all((_hist(delta, n, "count") or 0) >= 1 for n in names):
            return delta
        if time.monotonic() > deadline:
            return delta
        time.sleep(0.05)


def _post(client: httpx.Client, url: str, body: dict[str, Any]) -> tuple[dict[str, Any], float]:
    start = time.perf_counter()
    resp = client.post(f"{url}/v1/completions", json=body)
    elapsed = time.perf_counter() - start
    resp.raise_for_status()
    return resp.json(), elapsed


def probe_one(client: httpx.Client, prefill: str, decode: str, model: str, prompt: list[int],
              max_tokens: int) -> dict[str, Any]:
    request = {"model": model, "prompt": prompt, "max_tokens": max_tokens,
               "temperature": 0.0, "seed": 0}
    row: dict[str, Any] = {"prompt_tokens": len(prompt)}

    reset_prefix_cache(client, [prefill, decode])
    before = client.get(f"{prefill}/metrics").text
    agg, row["agg_client_s"] = _post(client, prefill, request)
    row["agg"] = engine_view(settle(client, prefill, before, [FINISHED]))

    reset_prefix_cache(client, [prefill, decode])
    p_before = client.get(f"{prefill}/metrics").text
    d_before = client.get(f"{decode}/metrics").text
    p_resp, row["pd_prefill_client_s"] = _post(client, prefill, prefill_body(request))
    kv = p_resp.get("kv_transfer_params") or {}
    row["num_kv_blocks"] = count_block_ids(kv.get("remote_block_ids"))
    d_resp, row["pd_decode_client_s"] = _post(client, decode, decode_body(request, p_resp))
    row["prefill"] = engine_view(settle(client, prefill, p_before, [FINISHED]))
    row["decode"] = engine_view(settle(client, decode, d_before, [FINISHED, TRANSFERRED]))

    if "ttft_s" in row["decode"]:
        row["pd_ttft_s"] = row["pd_prefill_client_s"] + row["decode"]["ttft_s"]
    row["match"] = completion_text(agg) == completion_text(d_resp)
    row["ok"] = bool(row["num_kv_blocks"]) and row["decode"].get("xfers", 0) >= 1
    return row


def cmd_run(args: argparse.Namespace) -> int:
    topo = load_topology(args.topology, model=args.model, kv_buffer_device=args.kv_buffer_device)
    prefill = topo.base_url(topo.by_role("prefill")[0])
    decode = topo.base_url(topo.by_role("decode")[0])
    over = [n for n in args.lengths if n + args.max_tokens > topo.max_model_len]
    if over:
        raise SystemExit(f"lengths {over} + max_tokens exceed max_model_len {topo.max_model_len}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"meta": {
        "topology": topo.name, "model": topo.model, "kv_buffer_device": topo.kv_buffer_device,
        "prefill": prefill, "decode": decode, "lengths": args.lengths, "repeats": args.repeats,
        "max_tokens": args.max_tokens, "seed": args.seed, "revision": revision(),
        "started": datetime.now(timezone.utc).isoformat(),
    }, "rows": []}
    rng = random.Random(args.seed)

    def prompt(n: int) -> list[int]:
        return [rng.randrange(*TOKEN_ID_RANGE) for _ in range(n)]

    with httpx.Client(timeout=args.timeout) as client:
        # first transfer between two engines includes the NIXL handshake: keep it out
        for _ in range(args.warmup):
            probe_one(client, prefill, decode, topo.model, prompt(1024), args.max_tokens)
        for n in args.lengths:
            for rep in range(args.repeats):
                try:
                    row = probe_one(client, prefill, decode, topo.model, prompt(n),
                                    args.max_tokens)
                except httpx.HTTPError as exc:
                    row = {"prompt_tokens": n, "ok": False,
                           "error": f"{type(exc).__name__}: {exc}"}
                row["repeat"] = rep
                report["rows"].append(row)
                out.write_text(json.dumps(report, indent=2))  # partial results survive
                xfer = row.get("decode", {}).get("xfer_s")
                print(f"n={n:5d} rep={rep} ok={row['ok']} match={row.get('match')} "
                      f"xfer={'-' if xfer is None else f'{1000 * xfer:.1f} ms'}", flush=True)
    report["meta"]["finished"] = datetime.now(timezone.utc).isoformat()
    out.write_text(json.dumps(report, indent=2))
    bad = sum(1 for r in report["rows"] if not r["ok"])
    print(f"{len(report['rows']) - bad}/{len(report['rows'])} ok -> {out}")
    return 1 if bad else 0


# --- analysis ---------------------------------------------------------------------------


def infer_block_size(rows: list[dict[str, Any]]) -> tuple[int | None, float | None]:
    """(block size, bytes per token) that explain bytes = ceil(n / B) * B * bytes_per_token.

    The candidate whose implied bytes-per-token is most constant across prompt lengths wins;
    on a tie (all prompt lengths multiples of both) the larger block is reported.
    """
    pts = [(r["prompt_tokens"], r["decode"]["kv_bytes"]) for r in rows
           if r.get("decode", {}).get("kv_bytes")]
    if not pts:
        return None, None
    best: tuple[float, int, float] | None = None
    for b in BLOCK_CANDIDATES:
        per_token = [nbytes / (math.ceil(n / b) * b) for n, nbytes in pts]
        mean = statistics.fmean(per_token)
        spread = (max(per_token) - min(per_token)) / mean
        key = (round(spread, 9), -b, mean)
        if best is None or key < best:
            best = key
    assert best is not None
    return -best[1], best[2]


def fit_transfer(rows: list[dict[str, Any]]) -> dict[str, float] | None:
    """Least squares: transfer seconds = latency + bytes / bandwidth."""
    pts = [(r["decode"]["kv_bytes"], r["decode"]["xfer_s"]) for r in rows
           if r.get("decode", {}).get("kv_bytes") and "xfer_s" in r["decode"]]
    if len({x for x, _ in pts}) < 2:
        return None
    xs, ys = zip(*pts, strict=True)
    slope, intercept = statistics.linear_regression(xs, ys)
    return {"latency_ms": 1000 * intercept,
            "bandwidth_mb_per_s": 1 / slope / 1e6 if slope > 0 else None,
            "r2": statistics.correlation(xs, ys) ** 2, "points": len(pts)}


def _median(values: list[float | None]) -> float | None:
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else 1000 * seconds


def per_length(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    table = []
    for n in sorted({r["prompt_tokens"] for r in rows}):
        group = [r for r in rows if r["prompt_tokens"] == n]
        dec = [r["decode"] for r in group]
        xfer = _median([d.get("xfer_s") for d in dec])
        nbytes = _median([d.get("kv_bytes") for d in dec])
        prefill = _median([r["prefill"].get("prefill_s") for r in group])
        agg_ttft = _median([r["agg"].get("ttft_s") for r in group])
        pd_ttft = _median([r.get("pd_ttft_s") for r in group])
        added = None if pd_ttft is None or agg_ttft is None else pd_ttft - agg_ttft
        table.append({
            "prompt_tokens": n,
            "runs": len(group),
            "kv_blocks": _median([r["num_kv_blocks"] for r in group]),
            "xfers_per_request": _median([d.get("xfers") for d in dec]),
            "kv_mib": None if nbytes is None else nbytes / 2**20,
            "xfer_ms": _ms(xfer),
            "xfer_mb_per_s": nbytes / xfer / 1e6 if nbytes and xfer else None,
            "prefill_ms": _ms(prefill),
            "prefill_tok_per_s": n / prefill if prefill else None,
            "agg_ttft_ms": _ms(agg_ttft),
            "pd_ttft_ms": _ms(pd_ttft),
            "added_ttft_ms": _ms(added),
            "matches": sum(1 for r in group if r.get("match")),
            "prefix_cache_hits": sum(r["prefill"].get("prefix_cache_hits", 0)
                                     + r["agg"].get("prefix_cache_hits", 0) for r in group),
        })
    return table


def analyze(report: dict[str, Any]) -> dict[str, Any]:
    rows = [r for r in report["rows"] if r.get("ok")]
    table = per_length(rows)
    block, per_token = infer_block_size(rows)
    break_even = next((t["prompt_tokens"] for t in table
                       if t["added_ttft_ms"] is not None and t["prefill_ms"] is not None
                       and t["prefill_ms"] >= t["added_ttft_ms"]), None)
    longest = next((t for t in reversed(table) if t["prefill_tok_per_s"]), None)
    needed = (per_token * longest["prefill_tok_per_s"] / 1e6
              if per_token and longest else None)
    return {
        **{k: report["meta"].get(k) for k in ("model", "kv_buffer_device", "topology",
                                               "revision")},
        "rows_ok": len(rows),
        "rows_total": len(report["rows"]),
        "block_size": block,
        "kv_bytes_per_token": per_token,
        "transfer_fit": fit_transfer(rows),
        "break_even_prompt_tokens": break_even,
        "bandwidth_to_match_prefill_mb_per_s": needed,
        "per_length": table,
    }


COLUMNS = [
    ("tokens", "prompt_tokens", "{}"), ("blocks", "kv_blocks", "{:.0f}"),
    ("KV MiB", "kv_mib", "{:.1f}"), ("xfers", "xfers_per_request", "{:.0f}"),
    ("xfer ms", "xfer_ms", "{:.1f}"),
    ("xfer MB/s", "xfer_mb_per_s", "{:.0f}"), ("prefill ms", "prefill_ms", "{:.1f}"),
    ("agg TTFT", "agg_ttft_ms", "{:.1f}"), ("P/D TTFT", "pd_ttft_ms", "{:.1f}"),
    ("added", "added_ttft_ms", "{:.1f}"), ("match", "matches", "{}"), ("runs", "runs", "{}"),
]


def _cell(fmt: str, value: Any) -> str:
    return "-" if value is None else fmt.format(value)


def print_model(m: dict[str, Any]) -> None:
    topo = f"{m['topology']}, " if m.get("topology") else ""
    print(f"\n## {m['model']}  ({topo}KV buffer: {m['kv_buffer_device']}, {m['rows_ok']}/"
          f"{m['rows_total']} requests ok)")
    rows = [[h for h, _, _ in COLUMNS]]
    rows += [[_cell(fmt, t[key]) for _, key, fmt in COLUMNS] for t in m["per_length"]]
    widths = [max(len(r[i]) for r in rows) for i in range(len(COLUMNS))]
    for r in rows:
        print("  ".join(c.rjust(w) for c, w in zip(r, widths, strict=True)))
    fit = m["transfer_fit"]
    if m["block_size"]:
        print(f"block size {m['block_size']} tokens, {m['kv_bytes_per_token']:.0f} KV bytes/token")
    if fit:
        bw = fit["bandwidth_mb_per_s"]
        print(f"transfer time = {fit['latency_ms']:.1f} ms + bytes / "
              f"{'-' if bw is None else f'{bw:.0f}'} MB/s  (r^2 {fit['r2']:.3f}, "
              f"{fit['points']} transfers)")
    be = m["break_even_prompt_tokens"]
    print("break-even prompt length: " + (f"{be} tokens" if be else
          "none in the measured range (added TTFT exceeds the prefill time moved)"))
    if m["bandwidth_to_match_prefill_mb_per_s"]:
        print(f"transfer matches recompute at {m['bandwidth_to_match_prefill_mb_per_s']:.0f} "
              "MB/s (KV bytes/token x prefill tokens/s at the longest prompt)")


def find_reports(paths: list[str]) -> list[Path]:
    found = []
    for p in map(Path, paths):
        found += [p] if p.is_file() else sorted(p.rglob("kv_probe.json"))
    return found


def cmd_analyze(args: argparse.Namespace) -> int:
    files = find_reports(args.paths)
    if not files:
        raise SystemExit(f"no kv_probe.json under {args.paths}")
    models = []
    for f in files:
        m = analyze(json.loads(f.read_text()))
        m["source"] = str(f)
        models.append(m)
        print_model(m)
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "kv_model.json").write_text(json.dumps(models, indent=2))
        with (out / "kv_probe.csv").open("w", newline="") as fh:
            keys = ["model", "topology", "kv_buffer_device", *models[0]["per_length"][0]]
            writer = csv.DictWriter(fh, fieldnames=keys)
            writer.writeheader()
            for m in models:
                for t in m["per_length"]:
                    writer.writerow({"model": m["model"], "topology": m.get("topology"),
                                     "kv_buffer_device": m["kv_buffer_device"], **t})
        print(f"\nwrote {out / 'kv_model.json'} and {out / 'kv_probe.csv'}")
    return 0


def cmd_plot(args: argparse.Namespace) -> int:
    import matplotlib  # only in the plotting environment (e.g. vLLM's CPU image)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    models = [analyze(json.loads(f.read_text())) for f in find_reports(args.paths)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")
    shades: dict[str, list[str]] = {k: list(v) for k, v in BUFFER_COLORS.items()}
    tab10 = iter(plt.get_cmap("tab10").colors * len(models))
    series = []
    for k, m in enumerate(models):
        t = m["per_length"]
        buffer = m["kv_buffer_device"]
        label = m["model"].split("/")[-1]
        if args.by_topology or not shades.get(buffer):
            color = next(tab10)
        else:
            color = shades[buffer].pop(0)
        label += (f", {m['topology']}" if args.by_topology
                  else f", {BUFFER_LABELS.get(buffer, buffer)}")
        marker = SERIES_MARKERS[k % len(SERIES_MARKERS)]
        style = {"color": color, "marker": marker, "ms": 5, "alpha": 0.85}
        n = [r["prompt_tokens"] for r in t]
        axes[0].plot(n, [r["xfer_ms"] for r in t], "-", **style)
        axes[0].plot(n, [r["prefill_ms"] for r in t], "--", **style)
        axes[1].plot(n, [r["added_ttft_ms"] for r in t], "-", **style)
        series.append(Line2D([], [], lw=2, label=label, **style))
    axes[0].set(xlabel="prompt length (tokens)", ylabel="time (ms, median per length)",
                title="KV transfer time vs prefill time (one request at a time)")
    axes[1].set(xlabel="prompt length (tokens)", ylabel="added TTFT (ms, median per length)",
                title="TTFT added by disaggregation (P/D TTFT − aggregated TTFT)")
    axes[1].axhline(0, color="grey", lw=0.8)
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].legend(handles=[
        Line2D([], [], color="black", ls="-", label="solid: KV transfer, prefill → decode"),
        Line2D([], [], color="black", ls="--", label="dashed: prefill, the compute it saves"),
    ], loc="upper left", fontsize=8)
    fig.legend(handles=series, loc="outside lower center", ncol=min(len(series), 3), fontsize=8,
               title="colour and marker: model and " + (
                   "transport variant (topology file)" if args.by_topology
                   else "where the KV cache is staged for transfer"))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    print(f"wrote {out}")
    return 0


def _lengths(text: str) -> list[int]:
    return [int(x) for x in text.split(",")]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-kvprobe", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="probe a running P/D topology")
    p.add_argument("topology")
    p.add_argument("--out", required=True, help="kv_probe.json to write")
    p.add_argument("--model", help="override the topology's model (as given to the launcher)")
    p.add_argument("--kv-buffer-device", choices=["cuda", "cpu"],
                   help="as given to the launcher (recorded in the report)")
    p.add_argument("--lengths", type=_lengths, default=DEFAULT_LENGTHS)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--warmup", type=int, default=2, help="unrecorded requests first")
    p.add_argument("--max-tokens", type=int, default=32)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--timeout", type=float, default=300)
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("analyze", help="cost model from kv_probe.json files")
    p.add_argument("paths", nargs="+", help="kv_probe.json files or directories to search")
    p.add_argument("--out", help="directory for kv_model.json and kv_probe.csv")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser("plot", help="transfer/prefill/added-TTFT plots (needs matplotlib)")
    p.add_argument("paths", nargs="+")
    p.add_argument("--out", required=True, help="PNG file")
    p.add_argument("--by-topology", action="store_true",
                   help="label curves with the topology too (e.g. transport variants)")
    p.set_defaults(func=cmd_plot)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
