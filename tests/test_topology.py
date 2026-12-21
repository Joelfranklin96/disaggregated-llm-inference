import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from pdcluster import launcher
from pdcluster.topology import (
    TOY_PROXY,
    TopologyError,
    build_command,
    build_router_command,
    kv_transfer_config,
    load_topology,
)

ROOT = Path(__file__).resolve().parents[1]
TOPOLOGIES = ROOT / "configs" / "topologies"
TWO_GPU = TOPOLOGIES / "2gpu_1p1d.yaml"


def _kv_config(argv: list[str]) -> dict:
    return json.loads(argv[argv.index("--kv-transfer-config") + 1])


def test_vllm_commands_follow_nixl_roles():
    topo = load_topology(TWO_GPU)
    p_argv, p_env = build_command(topo, topo.instance("prefill-0"))
    d_argv, d_env = build_command(topo, topo.instance("decode-0"))

    assert p_argv[:3] == ["vllm", "serve", "meta-llama/Llama-3.2-1B-Instruct"]
    assert _kv_config(p_argv)["kv_role"] == "kv_producer"
    assert _kv_config(d_argv)["kv_role"] == "kv_consumer"
    assert _kv_config(p_argv)["kv_connector"] == "NixlConnector"
    assert (p_env["CUDA_VISIBLE_DEVICES"], d_env["CUDA_VISIBLE_DEVICES"]) == ("0", "1")
    assert (p_env["VLLM_NIXL_SIDE_CHANNEL_PORT"], d_env["VLLM_NIXL_SIDE_CHANNEL_PORT"]) == (
        "5600", "5601")
    assert p_env["UCX_TLS"] == "tcp,cuda_copy"


def test_overrides_model_and_buffer_device():
    topo = load_topology(TWO_GPU, model="meta-llama/Llama-3.1-8B-Instruct", kv_buffer_device="cpu")
    argv, _ = build_command(topo, topo.instance("decode-0"))
    assert argv[2] == "meta-llama/Llama-3.1-8B-Instruct"
    assert _kv_config(argv)["kv_buffer_device"] == "cpu"


def test_non_ucx_backend_goes_to_extra_config(tmp_path):
    text = TWO_GPU.read_text().replace("backends: [UCX]", "backends: [LIBFABRIC]")
    path = tmp_path / "t.yaml"
    path.write_text(text)
    topo = load_topology(path)
    argv, _ = build_command(topo, topo.instance("prefill-0"))
    assert _kv_config(argv)["kv_connector_extra_config"] == {"backends": ["LIBFABRIC"]}


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("port: 8200", "port: 8100", "already used"),
        ("side_channel_port: 5601", "side_channel_port: 5600", "side channel port"),
        ("role: decode", "role: aggregated", "defined together"),
        ("node: gpu0\n    gpus: \"1\"", "node: nope\n    gpus: \"1\"", "unknown node"),
    ],
)
def test_validation_errors(tmp_path, old, new, message):
    text = TWO_GPU.read_text()
    assert old in text
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(TopologyError, match=message):
        load_topology(path)


@pytest.mark.parametrize("path", sorted(TOPOLOGIES.glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_topologies_load_and_have_a_target(path):
    topo = load_topology(path)
    if "_x2" in path.name:  # independent engines for equivalence controls: no single target
        assert [i.role for i in topo.instances] == ["aggregated", "aggregated"]
        with pytest.raises(TopologyError):
            topo.target_url()
        return
    assert topo.target_url().startswith("http://127.0.0.1:")


def test_transport_variants_differ_from_t0_only_in_transport_settings():
    base = load_topology(TOPOLOGIES / "2gpu_1p1d.yaml")
    for name in ("t1_loopback", "t2_ucx_all", "t3_shm", "t4_threads8"):
        topo = load_topology(TOPOLOGIES / f"2gpu_1p1d_{name}.yaml")
        assert (topo.args, topo.instances, topo.router) == (base.args, base.instances, base.router)
        assert topo.env["VLLM_SERVER_DEV_MODE"] == "1"
    t3 = load_topology(TOPOLOGIES / "2gpu_1p1d_t3_shm.yaml")
    assert t3.kv_buffer_device == "cpu" and t3.env["UCX_TLS"] == "sm,cuda_copy"
    t4 = load_topology(TOPOLOGIES / "2gpu_1p1d_t4_threads8.yaml")
    assert kv_transfer_config(t4, t4.instances[0])["kv_connector_extra_config"] == {
        "num_threads": 8}


def test_phase6_topologies_share_engine_settings_and_kv_cache():
    dp4 = load_topology(TOPOLOGIES / "4gpu_agg_dp4.yaml")
    pd = load_topology(TOPOLOGIES / "4gpu_1p3d.yaml")
    t0 = load_topology(TWO_GPU)
    assert dp4.args == pd.args
    assert "--kv-cache-memory-bytes=3556769792" in pd.args  # 424 blocks x 64 tokens x 128 KiB
    assert 3556769792 == 424 * 64 * 128 * 1024
    assert not any(a.startswith("--gpu-memory-utilization") for a in pd.args)
    assert {k: pd.env[k] for k in ("UCX_TLS", "UCX_NET_DEVICES")} == {
        k: t0.env[k] for k in ("UCX_TLS", "UCX_NET_DEVICES")}
    assert pd.kv_buffer_device == t0.kv_buffer_device == "cuda"
    (agg,) = dp4.instances
    assert agg.gpus == "0,1,2,3" and "--data-parallel-size=4" in agg.args
    assert [(i.role, i.gpus) for i in pd.instances] == [
        ("prefill", "0"), ("decode", "1"), ("decode", "2"), ("decode", "3")]
    argv = build_router_command(pd)
    ports = argv[argv.index("--decoder-ports") + 1:]
    assert ports == ["8200", "8201", "8202"]
    mock = load_topology(TOPOLOGIES / "mock_1p3d.yaml")
    assert [i.role for i in mock.instances] == [i.role for i in pd.instances]


def test_router_command_lists_pools():
    topo = load_topology(TWO_GPU)
    argv = build_router_command(topo)
    assert argv[1] == str(TOY_PROXY)
    assert argv[argv.index("--port") + 1] == "8000"
    assert argv[argv.index("--prefiller-ports") + 1] == "8100"
    assert argv[argv.index("--decoder-ports") + 1] == "8200"
    assert topo.target_url() == "http://127.0.0.1:8000"
    assert topo.health_urls()["router"] == "http://127.0.0.1:8000/healthcheck"


def test_render_includes_router(capsys):
    assert launcher.main(["render", str(TWO_GPU)]) == 0
    assert "toy_proxy_server.py --host 0.0.0.0 --port 8000" in capsys.readouterr().out


@pytest.mark.skipif(sys.platform == "win32", reason="launcher uses POSIX process checks")
def test_wait_fails_fast_when_an_instance_exits(tmp_path, capsys):
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    (tmp_path / launcher.PIDS_FILE).write_text(json.dumps({"prefill-0": proc.pid}))
    t0 = time.monotonic()
    assert launcher.main(["wait", str(TWO_GPU), "--timeout", "60", "--interval", "0.1",
                          "--run-dir", str(tmp_path)]) == 1
    assert time.monotonic() - t0 < 10
    assert "exited before ready" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("router:\n  node: gpu0\n  port: 8000", "router:\n  node: gpu0\n  port: 8100",
         "router: port 8100 already used"),
        ("router:\n  node: gpu0", "router:\n  node: gpu0\n  kind: magic", "router.kind"),
        ("router:\n  node: gpu0\n  port: 8000\n", "", "no router"),
    ],
)
def test_router_validation(tmp_path, old, new, message):
    text = TWO_GPU.read_text()
    assert old in text
    path = tmp_path / "bad.yaml"
    path.write_text(text.replace(old, new, 1))
    with pytest.raises(TopologyError, match=message):
        load_topology(path).target_url()


def test_vendored_proxy_matches_pinned_checksum():
    pins = dict(line.split("=", 1) for line in (ROOT / "configs/versions.env").read_text()
                .splitlines() if "=" in line and not line.startswith("#"))
    assert hashlib.sha256(TOY_PROXY.read_bytes()).hexdigest() == pins["VLLM_TOY_PROXY_SHA256"]
