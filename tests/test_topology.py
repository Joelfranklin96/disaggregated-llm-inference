import hashlib
import json
from pathlib import Path

import pytest

from pdcluster import launcher
from pdcluster.topology import (
    TOY_PROXY,
    TopologyError,
    build_command,
    build_router_command,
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
    assert load_topology(path).target_url().startswith("http://127.0.0.1:")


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
