import time
from pathlib import Path

import pytest
import yaml
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, generate_latest

from pdcluster import metrics

ROOT = Path(__file__).resolve().parents[1]
INF = float("inf")
EMPTY = {"counters": {}, "gauges": {}, "histograms": {}}


def test_parse_and_diff():
    reg = CollectorRegistry()
    c = Counter("vllm:prompt_tokens", "", ["model_name"], registry=reg).labels("m")
    g = Gauge("vllm:num_requests_waiting", "", ["model_name"], registry=reg).labels("m")
    h = Histogram("vllm:nixl_xfer_time_seconds", "", ["model_name"], buckets=(0.01, 0.1, 1.0),
                  registry=reg).labels("m")
    Counter("process_cpu", "not a vLLM metric", registry=reg).inc()
    c.inc(5)
    h.observe(0.005)
    before = metrics.parse(generate_latest(reg).decode())
    c.inc(7)
    g.set(3)
    for v in (0.05, 0.05, 0.5):
        h.observe(v)
    after = metrics.parse(generate_latest(reg).decode())

    d = metrics.diff(before, after)
    assert d["counters"] == {'vllm:prompt_tokens_total{model_name="m"}': 7.0}
    assert d["gauges"] == {'vllm:num_requests_waiting{model_name="m"}': 3.0}
    hist = d["histograms"]['vllm:nixl_xfer_time_seconds{model_name="m"}']
    assert hist["count"] == 3
    assert hist["sum"] == pytest.approx(0.6)
    assert hist["buckets"] == [[0.01, 0.0], [0.1, 2.0], [1.0, 3.0], [INF, 3.0]]


def test_quantile_interpolates_like_prometheus():
    assert metrics.quantile([[0.1, 0.0], [0.2, 10.0], [INF, 10.0]], 0.5) == pytest.approx(0.15)
    # everything above the last finite bucket: its bound is the best estimate
    assert metrics.quantile([[1.0, 0.0], [INF, 4.0]], 0.5) == 1.0
    assert metrics.quantile([[1.0, 0.0], [INF, 0.0]], 0.5) is None


def _with_types(text: str, types: dict[str, str]) -> str:
    """Re-add the # TYPE lines that the Phase 1 grep dropped, grouping each family's samples."""
    out = []
    for name, kind in types.items():
        out.append(f"# TYPE {name} {kind}")
        out += [line for line in text.splitlines()
                if line.startswith(name + "_") and "_created{" not in line]
    return "\n".join(out) + "\n"


def test_kv_transfer_summary_on_real_vllm_metrics():
    raw = (ROOT / "results/phase1/smoke_cuda/decode_nixl_metrics.txt").read_text()
    text = _with_types(raw, {"vllm:nixl_xfer_time_seconds": "histogram",
                             "vllm:nixl_bytes_transferred": "histogram",
                             "vllm:nixl_num_failed_transfers": "counter"})
    kv = metrics.kv_transfer_summary(metrics.diff(EMPTY, metrics.parse(text)))
    # Phase 1 (docs/phase1_results.md): 4 transfers, 26 blocks x 2 MiB in 157 ms
    assert kv["transfers"] == 4
    assert kv["bytes"] == 26 * 2 * 2**20
    assert kv["seconds"] == pytest.approx(0.157099)
    assert kv["mb_per_s"] == pytest.approx(347.1, abs=0.1)
    assert kv["failed"] == 0


def test_gauge_sampler(mock_pd):
    urls = {"decode-0": f"{mock_pd.urls['decode']}/metrics"}
    sampler = metrics.GaugeSampler(urls, interval=0.05)
    sampler.start()
    time.sleep(0.3)
    series = sampler.stop()["decode-0"]
    waiting = series['vllm:num_requests_waiting{engine="0",model_name="mock-llama"}']
    assert len(waiting["samples"]) >= 3
    assert waiting["max"] == 0.0


def test_prometheus_config_targets_every_engine():
    topo = str(ROOT / "configs/topologies/mock_1p1d.yaml")
    docker = yaml.safe_load(metrics.prometheus_config(topo))["scrape_configs"][0]
    assert [t["targets"] for t in docker["static_configs"]] == [
        ["host.docker.internal:8100"], ["host.docker.internal:8200"]]
    assert docker["static_configs"][1]["labels"] == {
        "instance_name": "decode-0", "role": "decode", "topology": "mock-1p1d"}
    plain = yaml.safe_load(metrics.prometheus_config(topo, docker=False))["scrape_configs"][0]
    assert plain["static_configs"][0]["targets"] == ["127.0.0.1:8100"]
