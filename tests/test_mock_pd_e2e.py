"""End-to-end P/D flow on mock engines started by the real launcher."""

import socket
import sys
from pathlib import Path

import httpx
import pytest
import yaml

from pdcluster import launcher
from pdcluster.pd_smoke import DEFAULT_PROMPTS, count_block_ids, run_smoke
from pdcluster.protocol import prefill_body

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(sys.platform == "win32",
                                reason="launcher uses POSIX process groups")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def cluster(tmp_path):
    raw = yaml.safe_load((ROOT / "configs/topologies/mock_1p1d.yaml").read_text())
    raw["mock"]["kv_lease_s"] = 2.0
    for inst in raw["instances"]:
        inst["port"] = _free_port()
    topo_path = tmp_path / "topo.yaml"
    topo_path.write_text(yaml.safe_dump(raw))
    run_dir = tmp_path / "run"

    assert launcher.main(["up", str(topo_path), "--run-dir", str(run_dir)]) == 0
    try:
        assert launcher.main(["wait", str(topo_path), "--timeout", "30",
                              "--interval", "0.2"]) == 0
        ports = {i["role"]: i["port"] for i in raw["instances"]}
        yield {role: f"http://127.0.0.1:{port}" for role, port in ports.items()}
    finally:
        assert launcher.main(["down", "--run-dir", str(run_dir), "--grace", "5"]) == 0


def test_pd_outputs_match_aggregated(cluster):
    report = run_smoke(cluster["prefill"], cluster["decode"], "mock-llama",
                       DEFAULT_PROMPTS, max_tokens=8, reference_url=cluster["prefill"])
    s = report["summary"]
    assert s["num_ok"] == s["num_match"] == len(DEFAULT_PROMPTS)
    long_prompt = report["results"][-1]
    assert long_prompt["num_kv_blocks"] > 10


def test_count_block_ids_handles_vllm_nesting():
    assert count_block_ids([[3, 4, 5]]) == 3
    assert count_block_ids([[0], [1, 2]]) == 3
    assert count_block_ids([7, 8]) == 2
    assert count_block_ids(None) == 0


def test_decode_fails_on_unknown_lease(cluster):
    request = {"model": "mock-llama", "prompt": "hello world", "max_tokens": 4}
    with httpx.Client(timeout=10) as client:
        p = client.post(f"{cluster['prefill']}/v1/completions", json=prefill_body(request)).json()
        p["kv_transfer_params"]["remote_request_id"] = "bogus"
        d = client.post(f"{cluster['decode']}/v1/completions",
                        json={**request, "kv_transfer_params": p["kv_transfer_params"]})
        assert d.status_code == 500
        metrics = client.get(f"{cluster['decode']}/metrics").text
        assert 'vllm:nixl_num_failed_transfers_total{model_name="mock-llama"} 1.0' in metrics


def test_role_enforcement_and_metrics(cluster):
    request = {"model": "mock-llama", "prompt": "hi", "max_tokens": 2}
    with httpx.Client(timeout=10) as client:
        r = client.post(f"{cluster['decode']}/v1/completions", json=prefill_body(request))
        assert r.status_code == 400
        text = client.get(f"{cluster['prefill']}/metrics").text
        for name in ("vllm:num_requests_running", "vllm:num_requests_waiting",
                     "vllm:kv_cache_usage_perc"):
            assert name in text
