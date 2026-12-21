"""Aggregated DP4 points measured on both drivers: the first session (595.112.07, stopped by a
host reboot) against the full session (595.112.13). Rates differ by about 1% because each
session planned them from its own capacity probe; points are paired by position in the plan.
Points the first session finished after the reboot (on the new driver) are left out.

Usage: python3 results/phase6/scripts/driver_check.py runs/<first session> runs/<full session>
"""
import json
import sys
from pathlib import Path

MODEL = "Llama-3.1-8B-Instruct"
REBOOT = "20261221-144030"  # engines received SIGTERM at 14:40:30 UTC
KEYS = [("req/s", "request_throughput"), ("TTFT p50", "median_ttft_ms"),
        ("TTFT p99", "p99_ttft_ms"), ("ITL p50", "median_itl_ms"), ("ITL p99", "p99_itl_ms")]


def points(session: Path, sub: str, before: str = "~") -> dict[str, list[tuple[float, dict]]]:
    out: dict[str, list[tuple[float, dict]]] = {}
    for f in (session / MODEL / "agg_dp4" / sub).glob("*/rate=*/bench.json"):
        b = json.loads(f.read_text())
        if b["date"] < before:
            out.setdefault(f.parts[-3], []).append((float(b["request_rate"]), b))
    return {w: sorted(v, key=lambda x: x[0]) for w, v in out.items()}


old, new = Path(sys.argv[1]), Path(sys.argv[2])
print("workload      point  rate .07 / .13   " + "   ".join(f"{k} .07 / .13" for k, _ in KEYS))
for sub in ("probe", "sweep", "repeat_1"):
    a, b = points(old, sub, REBOOT), points(new, sub)
    for w in sorted(set(a) & set(b)):
        for i, ((ra, pa), (rb, pb)) in enumerate(zip(a[w], b[w], strict=False)):
            cells = "   ".join(f"{pa[k]:7.2f} / {pb[k]:7.2f}" for _, k in KEYS)
            print(f"{w:12s} {sub[:6]:6s}{i}  {ra:5.3g} / {rb:5.3g}   {cells}")
