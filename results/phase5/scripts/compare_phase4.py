"""Phase 5 against Phase 3/4: P/D plans, goodput verdict changes, same-rate attainment.

P/D is `pd_cuda` in Phase 4 and `pd_T0` in Phase 5 (both GPU-staged KV over UCX TCP).
Scaled SLO cells are matched by their multipliers, since each phase scales its own baseline.

Usage: python3 results/phase5/scripts/compare_phase4.py
"""
import csv
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
P5_RUN = ROOT / "runs/phase5-20261221T074435Z"
MODELS = ["Llama-3.1-8B-Instruct", "Llama-3.2-1B-Instruct"]
RENAME = {"pd_cuda": "pd", "pd_T0": "pd"}

print("== capacities recorded in each plan.json, and the planned rates")
for m in MODELS:
    for label, f in [("phase3 agg", ROOT / f"results/phase3/{m}/agg/plan.json"),
                     ("phase3 pd_cuda", ROOT / f"results/phase3/{m}/pd_cuda/plan.json"),
                     ("phase5 pd_T0", P5_RUN / f"{m}/pd_T0/plan.json")]:
        p = json.loads(f.read_text())
        cap = {k: round(v, 3) for k, v in p["capacity"].items()}
        rates = {w: [x["rate"] for x in v] for w, v in p["workloads"].items()}
        print(f"{m:24s} {label:15s} capacity {cap}\n{'':40s} rates {rates}")


def verdicts(path: Path) -> dict[tuple, str]:
    out = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            scaled = r["grid"] == "scaled"
            key = (r["model"].split("/")[-1], r["workload"], r["grid"],
                   r["ttft_x"] if scaled else r["ttft_slo_ms"],
                   r["gap_x"] if scaled else r["gap_slo_ms"])
            for c in ("tpot", "worst_gap"):
                out[key + (c,)] = RENAME.get(r[f"winner_{c}"], r[f"winner_{c}"])
    return out


v4 = verdicts(ROOT / "results/phase4/max_rate.csv")
v5 = verdicts(ROOT / "results/phase5/goodput/max_rate.csv")
print("\n== verdict changes Phase 4 -> Phase 5 (pd = 1P1D, GPU-staged KV over TCP)")
groups: dict[tuple, Counter] = {}
for k in sorted(v5):
    groups.setdefault((k[0], k[1], k[2], k[5]), Counter())[(v4.get(k), v5[k])] += 1
for g, cnt in groups.items():
    changes = {f"{a}->{b}": n for (a, b), n in cnt.items() if a != b}
    same = sum(n for (a, b), n in cnt.items() if a == b)
    pd4 = sum(n for (a, _), n in cnt.items() if a == "pd")
    pd5 = sum(n for (_, b), n in cnt.items() if b == "pd")
    print(f"{g[0][:9]:9s} {g[1]:13s} {g[2]:8s} {g[3]:9s} pd wins {pd4:2d} -> {pd5:2d}; "
          f"unchanged {same:2d}; changed {changes}")


def attainment(path: Path) -> dict[tuple, dict]:
    rows = {}
    with path.open() as fh:
        for r in csv.DictReader(fh):
            rows[(r["model"].split("/")[-1], r["config"], r["workload"],
                  float(r["request_rate"]), r["grid"], float(r["ttft_slo_ms"]),
                  float(r["gap_slo_ms"]))] = r
    return rows


def cell(rows: dict, key: tuple) -> str:
    r = rows.get(key)
    if not r:
        return "-"
    return (f"{100 * float(r['attainment_tpot']):.0f}/"
            f"{100 * float(r['attainment_worst_gap']):.0f}")


g4 = attainment(ROOT / "results/phase4/goodput.csv")
g5 = attainment(ROOT / "results/phase5/goodput/goodput.csv")
m = "Llama-3.1-8B-Instruct"
print("\n== same offered rate, 8B, attainment TPOT / worst gap (%)")
for wl, rate, t, g in [("sharegpt", 1.11, 1000, 50), ("sharegpt", 3.32, 1000, 50),
                       ("sharegpt", 3.32, 250, 100), ("sharegpt", 2.21, 250, 100),
                       ("decode_heavy", 0.508, 1000, 25), ("decode_heavy", 1.02, 1000, 25),
                       ("prefill_heavy", 0.796, 5000, 200), ("prefill_heavy", 0.796, 2000, 200)]:
    slo = (wl, rate, "absolute", float(t), float(g))
    print(f"{wl:13s} {rate:5} TTFT<={t:4d} gap<={g:3d}:  "
          f"agg P5 {cell(g5, (m, 'agg', *slo)):8s} agg P3 {cell(g4, (m, 'agg', *slo)):8s} "
          f"pd_cuda P3 {cell(g4, (m, 'pd_cuda', *slo)):8s} pd_T0 P5 {cell(g5, (m, 'pd_T0', *slo))}")
