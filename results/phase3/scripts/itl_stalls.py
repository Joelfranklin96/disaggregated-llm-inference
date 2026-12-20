"""Inter-token gap counts per sweep point, from the per-request ITLs in each bench.json.

"stalled req%" is the share of requests with at least one gap above 100 ms.

Usage: python3 itl_stalls.py runs/<session>
"""
import json
import sys
from pathlib import Path

R = Path(sys.argv[1])
print(f"{'model':24} {'config':8} {'workload':14} {'rate':>6} {'itls':>7} {'>50ms%':>7} "
      f"{'>100ms%':>8} {'p99.9':>7} {'max':>7} {'stalled req%':>12}")
for bench in sorted(R.glob("*/*/sweep/*/rate=*/bench.json")):
    model, config = bench.parts[-6], bench.parts[-5]
    d = json.loads(bench.read_text())
    s = sorted(x for req in d["itls"] for x in req)
    if not s:
        continue
    over_50 = 100 * sum(x > 0.05 for x in s) / len(s)
    over_100 = 100 * sum(x > 0.1 for x in s) / len(s)
    p999 = 1000 * s[int(0.999 * (len(s) - 1))]
    stalled = 100 * sum(any(x > 0.1 for x in req) for req in d["itls"]) / len(d["itls"])
    print(f"{model:24} {config:8} {d['workload']:14} {d['request_rate']:>6} {len(s):>7} "
          f"{over_50:>7.2f} {over_100:>8.2f} {p999:>7.1f} {1000 * s[-1]:>7.1f} {stalled:>12.1f}")
