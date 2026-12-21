"""Percentiles of each request's largest inter-token gap (ms), 8B, Phase 3 vs Phase 5.

Usage (venv active, for pdcluster.bench): python3 results/phase5/scripts/worst_gaps.py
"""
from pathlib import Path

from pdcluster.bench import load_point

RUNS = Path(__file__).resolve().parents[3] / "runs"
SESSIONS = {"P3": RUNS / "phase3-20261218T232403Z", "P5": RUNS / "phase5-20261221T074435Z"}
MODEL = "Llama-3.1-8B-Instruct"


def pct(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


for wl in ("decode_heavy", "sharegpt"):
    for tag, root in SESSIONS.items():
        for cfg in ("agg", "pd_cuda", "pd_T0"):
            d = root / MODEL / cfg / "sweep"
            if not d.exists():
                continue
            for f in sorted(d.rglob("bench.json")):
                p = load_point(f)
                if p.workload != wl or p.rate == float("inf"):
                    continue
                g = [1000 * x for x in p.worst_gap]
                print(f"{wl:12s} {tag} {cfg:7s} {p.rate:5.3g}  worst gap p10 {pct(g, .1):5.1f} "
                      f"p50 {pct(g, .5):5.1f} p90 {pct(g, .9):5.1f} max {max(g):5.1f}  "
                      f">25ms {100 * sum(x > 25 for x in g) / len(g):3.0f}%")
