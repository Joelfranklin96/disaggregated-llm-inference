"""Where the larger inter-token gaps on decode_heavy come from.

Per point: gaps above 1.3x the point's median ITL per request, against the requests that
arrive at the same engine while a request runs (rate / engines x mean latency). For 1P3D the
requests are grouped by decoder (the proxy's round-robin sends request i to decoder i mod 3),
and gaps within 15 ms of each other on one decoder are merged into one moment, so a pause of
the whole engine counts once however many requests it delays. A moment "coincides" when
another decoder has one within 15 ms; chance level is the share of the run those windows
cover. Gaps above 45 ms are listed with their time and decoders.

Usage: python3 results/phase6/scripts/decode_pauses.py runs/<session>
"""
import json
import statistics
import sys
from pathlib import Path

ENGINES = {"agg_dp4": 4, "pd_1p3d": 3}
MERGE = 0.015
root = Path(sys.argv[1]) / "Llama-3.1-8B-Instruct"
for cfg, engines in ENGINES.items():
    for f in sorted((root / cfg / "sweep" / "decode_heavy").glob("rate=*/bench.json")):
        b = json.loads(f.read_text())
        med = statistics.median(x for r in b["itls"] for x in r)
        big = statistics.mean(sum(x > 1.3 * med for x in r) for r in b["itls"])
        arrivals = b["request_rate"] / engines * statistics.mean(b["latencies"])
        line = (f"{cfg:8s} {b['request_rate']:5.3g} req/s: median ITL {1000 * med:4.1f} ms, "
                f"gaps > 1.3x median per request {big:4.1f}, arrivals per engine during a "
                f"request {arrivals:4.1f}")
        if cfg == "pd_1p3d":
            t0 = min(b["start_times"])
            per: list[list[list[float]]] = []
            long_gaps = []
            for unit in range(engines):
                ev = []
                for i in range(unit, len(b["itls"]), engines):
                    t = b["start_times"][i] - t0 + b["ttfts"][i]
                    for x in b["itls"][i]:
                        t += x
                        if x > 1.3 * med:
                            ev.append(t)
                        if x > 0.045:
                            long_gaps.append((t, unit, x))
                merged: list[list[float]] = []
                for t in sorted(ev):
                    if merged and t - merged[-1][0] <= MERGE:
                        merged[-1][1] += 1
                    else:
                        merged.append([t, 1])
                per.append(merged)
            hit = [m[1] for u in per for m in u]
            shared = sum(any(abs(m[0] - o[0]) <= MERGE for v in per if v is not u for o in v)
                         for u in per for m in u)
            span = max(m[0] for u in per for m in u)
            chance = statistics.mean(
                min(1.0, sum(len(v) for v in per if v is not u) * 2 * MERGE / span) for u in per)
            requests = [len(range(u, len(b["itls"]), engines)) for u in range(engines)]
            line += (f"; per decoder {[len(u) for u in per]} pause moments for {requests} "
                     f"requests, requests delayed per moment median {statistics.median(hit):g}, "
                     f"coinciding with another decoder {100 * shared / len(hit):.0f}% "
                     f"(chance {100 * chance:.0f}%)")
            if long_gaps:
                ts = [g[0] for g in long_gaps]
                ms = [1000 * g[2] for g in long_gaps]
                line += (f"; {len(long_gaps)} gaps > 45 ms ({min(ms):.0f}-{max(ms):.0f} ms) "
                         f"at {min(ts):.2f}-{max(ts):.2f} s on decoders "
                         f"{sorted({g[1] for g in long_gaps})}")
        print(line)
