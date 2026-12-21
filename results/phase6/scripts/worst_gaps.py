"""Percentiles of each request's largest inter-token gap (ms) per sweep point, and the share
of requests whose largest gap exceeds 25 and 35 ms.

Usage (venv active, for pdcluster.bench):
    python3 results/phase6/scripts/worst_gaps.py runs/<session>
"""
import sys
from pathlib import Path

from pdcluster.bench import load_point


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


files = Path(sys.argv[1]).glob("*/*/sweep/*/rate=*/bench.json")
for f in sorted(files, key=lambda f: (f.parts[-3], f.parts[-5])):
    p = load_point(f)
    g = [1000 * x for x in p.worst_gap]
    print(f"{p.workload:12s} {f.parts[-5]:8s} {p.rate:5.3g}  worst gap p10 {pct(g, .1):5.1f} "
          f"p50 {pct(g, .5):5.1f} p90 {pct(g, .9):5.1f} max {max(g):5.1f}  "
          f">25ms {100 * sum(x > 25 for x in g) / len(g):3.0f}%  "
          f">35ms {100 * sum(x > 35 for x in g) / len(g):3.0f}%")
