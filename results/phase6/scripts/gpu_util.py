"""Mean GPU utilization per GPU while each topology ran (bring-up included).

The time windows are the session's step headers in session.log; gpu.csv has one sample per
GPU every 5 s.

Usage: python3 results/phase6/scripts/gpu_util.py results/phase6
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

res = Path(sys.argv[1])
steps = re.findall(r"=== \[(\d\d:\d\d:\d\d) \+\d+m\] (.*)", (res / "session.log").read_text())
windows = {}
for (start, title), (end, _) in zip(steps, steps[1:] + [("23:59:59", "")], strict=True):
    for cfg in ("agg_dp4", "pd_1p3d"):
        if f"/{cfg}:" in title:
            windows[cfg] = (start, end)
util = defaultdict(list)
with open(res / "gpu.csv") as fh:
    for row in csv.reader(fh):
        if row[0].startswith("timestamp"):
            continue
        t = row[0].split()[1][:8]
        for cfg, (start, end) in windows.items():
            if start <= t < end:
                util[cfg, row[1].strip()].append(float(row[2].strip().rstrip(" %")))
for (cfg, gpu), v in sorted(util.items()):
    print(f"{cfg:8s} {windows[cfg][0]}-{windows[cfg][1]} GPU{gpu}: mean utilization "
          f"{sum(v) / len(v):3.0f}% ({len(v)} samples)")
