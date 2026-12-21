"""P/D capacity-probe throughput (rate=inf, 64 requests) per workload, Phase 3 and Phase 5.

Usage: python3 results/phase5/scripts/probe_capacity.py
"""
import json
from pathlib import Path

RUNS = Path(__file__).resolve().parents[3] / "runs"
for pattern in ("phase3-20261218T232403Z/*/pd_cuda/probe", "phase5-20261221T074435Z/*/pd_T0/probe"):
    for probe in sorted(RUNS.glob(pattern)):
        for f in sorted(probe.rglob("bench.json")):
            b = json.loads(f.read_text())
            model, config, workload = probe.parts[-3], probe.parts[-2], f.parts[-3]
            print(f"{model:24s} {config:7s} {workload:14s} "
                  f"req/s {b['request_throughput']:6.3f}  TTFT p50 {b['median_ttft_ms']:8.1f} ms")
