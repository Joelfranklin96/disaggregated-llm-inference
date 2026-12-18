"""Per-run capture of the engines' Prometheus metrics, and the scrape config for dashboards.

Counters and histograms are cumulative, so a benchmark point's share is the difference between
a /metrics snapshot taken before and one taken after it. Gauges (queue depth, running requests,
KV-cache usage) only mean something over time, so they are sampled during the point.

    pdcluster-metrics prometheus-config configs/topologies/mock_1p1d.yaml > prometheus.yaml
"""

from __future__ import annotations

import argparse
import threading
import time
from typing import Any

import httpx
import yaml
from prometheus_client.parser import text_string_to_metric_families

from pdcluster.topology import load_topology

PREFIX = "vllm:"

# {"counters": {series: value}, "gauges": {series: value},
#  "histograms": {series: {"buckets": [[le, cumulative_count], ...], "count": n, "sum": s}}}
Snapshot = dict[str, dict[str, Any]]


def series_key(name: str, labels: dict[str, str]) -> str:
    inner = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()) if k != "le")
    return f"{name}{{{inner}}}"


def parse(text: str, prefix: str = PREFIX) -> Snapshot:
    snap: Snapshot = {"counters": {}, "gauges": {}, "histograms": {}}
    for family in text_string_to_metric_families(text):
        if not family.name.startswith(prefix):
            continue
        for s in family.samples:
            if s.name.endswith("_created"):
                continue
            if family.type == "counter":
                snap["counters"][series_key(s.name, s.labels)] = s.value
            elif family.type == "gauge":
                snap["gauges"][series_key(s.name, s.labels)] = s.value
            elif family.type == "histogram":
                h = snap["histograms"].setdefault(series_key(family.name, s.labels),
                                                  {"buckets": [], "count": 0.0, "sum": 0.0})
                if s.name.endswith("_bucket"):
                    h["buckets"].append([float(s.labels["le"]), s.value])
                elif s.name.endswith("_count"):
                    h["count"] = s.value
                elif s.name.endswith("_sum"):
                    h["sum"] = s.value
    for h in snap["histograms"].values():
        h["buckets"].sort()
    return snap


def diff(before: Snapshot, after: Snapshot) -> Snapshot:
    """after - before for counters and histograms; gauges are taken from ``after``."""
    counters = {k: v - before["counters"].get(k, 0.0) for k, v in after["counters"].items()}
    histograms = {}
    for key, h in after["histograms"].items():
        b = before["histograms"].get(key, {"buckets": [], "count": 0.0, "sum": 0.0})
        b_buckets = dict((le, c) for le, c in b["buckets"])
        histograms[key] = {
            "buckets": [[le, c - b_buckets.get(le, 0.0)] for le, c in h["buckets"]],
            "count": h["count"] - b["count"],
            "sum": h["sum"] - b["sum"],
        }
    return {"counters": counters, "gauges": dict(after["gauges"]), "histograms": histograms}


def quantile(buckets: list[list[float]], q: float) -> float | None:
    """Prometheus ``histogram_quantile``: linear interpolation inside the matching bucket."""
    if not buckets or buckets[-1][1] <= 0:
        return None
    rank = q * buckets[-1][1]
    prev_le, prev_count = 0.0, 0.0
    for le, count in buckets:
        if count >= rank:
            if le == float("inf"):
                return prev_le  # beyond the last finite bucket: its upper bound is all we know
            if count == prev_count:
                return le
            return prev_le + (le - prev_le) * (rank - prev_count) / (count - prev_count)
        prev_le, prev_count = le, count
    return prev_le


def summarize_histogram(h: dict[str, Any]) -> dict[str, Any]:
    n = h["count"]
    return {
        "count": n,
        "sum": h["sum"],
        "mean": h["sum"] / n if n else None,
        # bucket-interpolated, so only as precise as the bucket boundaries
        "p50": quantile(h["buckets"], 0.5),
        "p90": quantile(h["buckets"], 0.9),
        "p99": quantile(h["buckets"], 0.99),
        "buckets": h["buckets"],
    }


def select(snap_part: dict[str, Any], name: str) -> list[Any]:
    """All series of one metric (any labels)."""
    return [v for k, v in snap_part.items() if k.split("{", 1)[0] == name]


def merge_histograms(hists: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[float, float] = {}
    for h in hists:
        for le, c in h["buckets"]:
            buckets[le] = buckets.get(le, 0.0) + c
    return {"buckets": [[le, c] for le, c in sorted(buckets.items())],
            "count": sum(h["count"] for h in hists), "sum": sum(h["sum"] for h in hists)}


def _ms(seconds: float | None) -> float | None:
    return None if seconds is None else 1000 * seconds


def kv_transfer_summary(delta: Snapshot) -> dict[str, Any] | None:
    """Headline NIXL numbers for one instance (the decode side records the reads)."""
    times = select(delta["histograms"], "vllm:nixl_xfer_time_seconds")
    if not times:
        return None
    t = merge_histograms(times)
    nbytes = merge_histograms(select(delta["histograms"], "vllm:nixl_bytes_transferred"))["sum"]
    return {
        "transfers": t["count"],
        "bytes": nbytes,
        "seconds": t["sum"],
        "mean_ms": _ms(t["sum"] / t["count"]) if t["count"] else None,
        "p50_ms": _ms(quantile(t["buckets"], 0.5)),
        "p99_ms": _ms(quantile(t["buckets"], 0.99)),
        "mb_per_s": nbytes / t["sum"] / 1e6 if t["sum"] else None,
        "failed": sum(select(delta["counters"], "vllm:nixl_num_failed_transfers_total")),
        "expired": sum(select(delta["counters"], "vllm:nixl_num_kv_expired_reqs_total")),
    }


def scrape(client: httpx.Client, urls: dict[str, str]) -> dict[str, str]:
    """Raw /metrics text per instance."""
    out = {}
    for name, url in urls.items():
        resp = client.get(url)
        resp.raise_for_status()
        out[name] = resp.text
    return out


class GaugeSampler(threading.Thread):
    """Polls every instance's gauges at a fixed interval until stopped."""

    def __init__(self, urls: dict[str, str], interval: float = 1.0):
        super().__init__(daemon=True)
        self.urls = urls
        self.interval = interval
        self.samples: dict[str, dict[str, list[list[float]]]] = {n: {} for n in urls}
        self._halt = threading.Event()  # not `_stop`: Thread uses that name internally

    def run(self) -> None:
        start = time.monotonic()
        with httpx.Client(timeout=max(self.interval, 2.0)) as client:
            while True:
                t = round(time.monotonic() - start, 3)
                for name, url in self.urls.items():
                    try:
                        gauges = parse(client.get(url).text)["gauges"]
                    except (httpx.HTTPError, ValueError):
                        continue
                    for key, value in gauges.items():
                        self.samples[name].setdefault(key, []).append([t, value])
                if self._halt.wait(self.interval):
                    return

    def stop(self) -> dict[str, dict[str, Any]]:
        self._halt.set()
        self.join()
        return {
            name: {
                key: {"mean": sum(v for _, v in pts) / len(pts), "max": max(v for _, v in pts),
                      "samples": pts}
                for key, pts in series.items()
            }
            for name, series in self.samples.items()
        }


DOCKER_HOST_ALIAS = "host.docker.internal"


def prometheus_config(topology: str, docker: bool = True, interval: str = "2s") -> str:
    """Scrape config for every engine of a topology (Prometheus running in Docker by default)."""
    topo = load_topology(topology)
    targets = []
    for inst in topo.instances:
        host = topo.nodes[inst.node].host
        if docker and host in ("127.0.0.1", "localhost"):
            host = DOCKER_HOST_ALIAS  # Docker Desktop: how containers reach the host/WSL
        targets.append({"targets": [f"{host}:{inst.port}"],
                        "labels": {"instance_name": inst.name, "role": inst.role,
                                   "topology": topo.name}})
    config = {
        "global": {"scrape_interval": interval, "evaluation_interval": "30s"},
        "scrape_configs": [{"job_name": "vllm", "static_configs": targets}],
    }
    return yaml.safe_dump(config, sort_keys=False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-metrics", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prometheus-config", help="print a Prometheus scrape config")
    p.add_argument("topology")
    p.add_argument("--no-docker", action="store_true",
                   help=f"keep loopback targets instead of rewriting them to {DOCKER_HOST_ALIAS}")
    p.add_argument("--interval", default="2s")
    args = parser.parse_args(argv)
    print(prometheus_config(args.topology, docker=not args.no_docker, interval=args.interval),
          end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
