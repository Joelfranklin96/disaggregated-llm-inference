import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from pdcluster import launcher

ROOT = Path(__file__).resolve().parents[1]


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def mock_pd(tmp_path):
    """mock_1p1d.yaml (prefill, decode, vLLM's toy proxy) started by the real launcher."""
    if sys.platform == "win32":
        pytest.skip("launcher uses POSIX process groups")
    raw = yaml.safe_load((ROOT / "configs/topologies/mock_1p1d.yaml").read_text())
    raw["mock"]["kv_lease_s"] = 2.0
    for inst in raw["instances"]:
        inst["port"] = _free_port()
    raw["router"]["port"] = _free_port()
    topo_path = tmp_path / "topo.yaml"
    topo_path.write_text(yaml.safe_dump(raw))
    run_dir = tmp_path / "run"

    assert launcher.main(["up", str(topo_path), "--run-dir", str(run_dir)]) == 0
    try:
        assert launcher.main(["wait", str(topo_path), "--timeout", "30",
                              "--interval", "0.2", "--run-dir", str(run_dir)]) == 0
        urls = {i["role"]: f"http://127.0.0.1:{i['port']}" for i in raw["instances"]}
        urls["router"] = f"http://127.0.0.1:{raw['router']['port']}"
        yield SimpleNamespace(topology=topo_path, urls=urls, run_dir=run_dir)
    finally:
        assert launcher.main(["down", "--run-dir", str(run_dir), "--grace", "5"]) == 0


@pytest.fixture
def mock_x2(tmp_path):
    """mock_agg_x2.yaml: two aggregated mock engines, the second flipping tokens from 40 on."""
    if sys.platform == "win32":
        pytest.skip("launcher uses POSIX process groups")
    raw = yaml.safe_load((ROOT / "configs/topologies/mock_agg_x2.yaml").read_text())
    for inst in raw["instances"]:
        inst["port"] = _free_port()
    topo_path = tmp_path / "x2.yaml"
    topo_path.write_text(yaml.safe_dump(raw))
    run_dir = tmp_path / "run_x2"

    assert launcher.main(["up", str(topo_path), "--run-dir", str(run_dir)]) == 0
    try:
        assert launcher.main(["wait", str(topo_path), "--timeout", "30",
                              "--interval", "0.2"]) == 0
        urls = {i["name"]: f"http://127.0.0.1:{i['port']}" for i in raw["instances"]}
        yield SimpleNamespace(topology=topo_path, urls=urls, run_dir=run_dir)
    finally:
        assert launcher.main(["down", "--run-dir", str(run_dir), "--grace", "5"]) == 0
