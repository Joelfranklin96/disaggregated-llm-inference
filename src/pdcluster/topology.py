"""Declarative P/D topology: which instances run where, and the exact commands to start them.

A topology YAML lists nodes (hosts) and engine instances (role, GPUs, ports). ``build_command``
turns each instance into a ``vllm serve`` invocation plus environment, or into a mock-engine
invocation for local testing. The launcher executes these; nothing else in the project
constructs engine command lines.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ROLES = ("prefill", "decode", "aggregated")
ENGINES = ("vllm", "mock")
KV_ROLE = {"prefill": "kv_producer", "decode": "kv_consumer"}


class TopologyError(ValueError):
    pass


@dataclass
class Node:
    name: str
    host: str  # address other nodes and the router use to reach this node


@dataclass
class Instance:
    name: str
    role: str
    node: str
    port: int
    gpus: str = ""
    tp: int = 1
    side_channel_port: int | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)


@dataclass
class Topology:
    name: str
    engine: str
    model: str
    max_model_len: int
    kv_buffer_device: str
    kv_backends: list[str]
    kv_extra_config: dict[str, Any]
    args: list[str]
    env: dict[str, str]
    mock: dict[str, Any]
    nodes: dict[str, Node]
    instances: list[Instance]

    def instance(self, name: str) -> Instance:
        for inst in self.instances:
            if inst.name == name:
                return inst
        raise KeyError(name)

    def base_url(self, inst: Instance) -> str:
        return f"http://{self.nodes[inst.node].host}:{inst.port}"

    def by_role(self, role: str) -> list[Instance]:
        return [i for i in self.instances if i.role == role]


def load_topology(
    path: str | Path,
    model: str | None = None,
    kv_buffer_device: str | None = None,
) -> Topology:
    raw = yaml.safe_load(Path(path).read_text())
    kv = raw.get("kv_transfer", {})
    topo = Topology(
        name=raw["name"],
        engine=raw.get("engine", "vllm"),
        model=model or raw["model"],
        max_model_len=int(raw.get("max_model_len", 8192)),
        kv_buffer_device=kv_buffer_device or kv.get("buffer_device", "cuda"),
        kv_backends=list(kv.get("backends", ["UCX"])),
        kv_extra_config=dict(kv.get("extra_config", {})),
        args=[str(a) for a in raw.get("args", [])],
        env={k: str(v) for k, v in raw.get("env", {}).items()},
        mock=dict(raw.get("mock", {})),
        nodes={n["name"]: Node(n["name"], n["host"]) for n in raw["nodes"]},
        instances=[
            Instance(
                name=i["name"],
                role=i["role"],
                node=i["node"],
                port=int(i["port"]),
                gpus=str(i.get("gpus", "")),
                tp=int(i.get("tp", 1)),
                side_channel_port=i.get("side_channel_port"),
                args=[str(a) for a in i.get("args", [])],
                env={k: str(v) for k, v in i.get("env", {}).items()},
            )
            for i in raw["instances"]
        ],
    )
    _validate(topo)
    return topo


def _validate(topo: Topology) -> None:
    if topo.engine not in ENGINES:
        raise TopologyError(f"engine must be one of {ENGINES}, got {topo.engine!r}")
    if topo.kv_buffer_device not in ("cuda", "cpu"):
        raise TopologyError("kv_transfer.buffer_device must be 'cuda' or 'cpu'")
    names, ports, side_ports = set(), set(), set()
    for inst in topo.instances:
        if inst.name in names:
            raise TopologyError(f"duplicate instance name {inst.name!r}")
        names.add(inst.name)
        if inst.role not in ROLES:
            raise TopologyError(f"{inst.name}: role must be one of {ROLES}")
        if inst.node not in topo.nodes:
            raise TopologyError(f"{inst.name}: unknown node {inst.node!r}")
        if (inst.node, inst.port) in ports:
            raise TopologyError(f"{inst.name}: port {inst.port} already used on {inst.node}")
        ports.add((inst.node, inst.port))
        if inst.role in KV_ROLE and topo.engine == "vllm":
            if inst.side_channel_port is None:
                raise TopologyError(f"{inst.name}: side_channel_port required for {inst.role}")
            # vLLM uses base_port + dp_rank per worker, so reserve one port per instance.
            key = (inst.node, int(inst.side_channel_port))
            if key in side_ports or key in ports:
                raise TopologyError(f"{inst.name}: side channel port collides on {inst.node}")
            side_ports.add(key)
    if not topo.by_role("prefill") and not topo.by_role("aggregated"):
        raise TopologyError("topology needs at least one prefill or aggregated instance")
    if bool(topo.by_role("prefill")) != bool(topo.by_role("decode")):
        raise TopologyError("prefill and decode instances must be defined together")


def kv_transfer_config(topo: Topology, inst: Instance) -> dict[str, Any] | None:
    if inst.role not in KV_ROLE:
        return None
    config: dict[str, Any] = {
        "kv_connector": "NixlConnector",
        "kv_role": KV_ROLE[inst.role],
        "kv_buffer_device": topo.kv_buffer_device,
        "kv_load_failure_policy": "fail",
    }
    extra = dict(topo.kv_extra_config)
    if topo.kv_backends != ["UCX"]:
        extra["backends"] = topo.kv_backends
    if extra:
        config["kv_connector_extra_config"] = extra
    return config


def build_command(topo: Topology, inst: Instance) -> tuple[list[str], dict[str, str]]:
    """Return (argv, env overrides) for one instance."""
    node = topo.nodes[inst.node]
    env = {**topo.env, **inst.env}
    if inst.gpus:
        env["CUDA_VISIBLE_DEVICES"] = inst.gpus

    if topo.engine == "mock":
        argv = [
            sys.executable, "-m", "pdcluster.mock_engine",
            "--role", inst.role,
            "--host", "0.0.0.0",
            "--port", str(inst.port),
            "--engine-id", inst.name,
            "--advertise-host", node.host,
            "--model", topo.model,
        ]
        for key, value in topo.mock.items():
            argv += [f"--{key.replace('_', '-')}", str(value)]
        return argv + inst.args, env

    argv = [
        "vllm", "serve", topo.model,
        "--host", "0.0.0.0",
        "--port", str(inst.port),
        "--max-model-len", str(topo.max_model_len),
        "--tensor-parallel-size", str(inst.tp),
        *topo.args,
        *inst.args,
    ]
    kv_config = kv_transfer_config(topo, inst)
    if kv_config is not None:
        argv += ["--kv-transfer-config", json.dumps(kv_config, separators=(",", ":"))]
        env["VLLM_NIXL_SIDE_CHANNEL_HOST"] = node.host
        env["VLLM_NIXL_SIDE_CHANNEL_PORT"] = str(inst.side_channel_port)
    return argv, env
