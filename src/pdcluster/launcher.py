"""Start, health-check and stop the engine instances (and router) of a topology on this node.

Usage (run on each node, inside the pinned vLLM container on GPU hosts):
    pdcluster-launch render configs/topologies/2gpu_1p1d.yaml
    pdcluster-launch up     configs/topologies/2gpu_1p1d.yaml --node gpu0 --run-dir runs/smoke
    pdcluster-launch wait   configs/topologies/2gpu_1p1d.yaml --timeout 900 --run-dir runs/smoke
    pdcluster-launch down   --run-dir runs/smoke
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

from pdcluster.topology import Topology, build_command, build_router_command, load_topology

PIDS_FILE = "pids.json"


def _load(args: argparse.Namespace) -> Topology:
    return load_topology(args.topology, model=args.model, kv_buffer_device=args.kv_buffer_device)


def _local_node(topo: Topology, node: str | None) -> str:
    if node is None:
        if len(topo.nodes) != 1:
            raise SystemExit("--node is required for multi-node topologies")
        node = next(iter(topo.nodes))
    if node not in topo.nodes:
        raise SystemExit(f"unknown node {node!r}; known: {sorted(topo.nodes)}")
    return node


def _local_instances(topo: Topology, node: str | None):
    node = _local_node(topo, node)
    return [i for i in topo.instances if i.node == node]


def _local_router(topo: Topology, node: str | None) -> list[str] | None:
    if topo.router is None or topo.router.node != _local_node(topo, node):
        return None
    return build_router_command(topo)


def _alive(pid: int) -> bool:
    try:
        # A child of this process that exited stays a zombie (and passes kill(pid, 0)) until
        # reaped; that happens when `up` and `down` run in one process, e.g. in tests.
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except ChildProcessError:
        pass  # not our child: started by an earlier `pdcluster-launch up`
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def cmd_render(args: argparse.Namespace) -> int:
    topo = _load(args)
    instances = _local_instances(topo, args.node) if args.node else topo.instances
    for inst in instances:
        argv, env = build_command(topo, inst)
        env_str = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
        print(f"# {inst.name} ({inst.role}) on {inst.node} -> {topo.base_url(inst)}")
        print(f"{env_str} {shlex.join(argv)}".strip())
        print()
    router = _local_router(topo, args.node) if args.node else (
        build_router_command(topo) if topo.router else None)
    if router:
        print(f"# router ({topo.router.kind}) -> {topo.router_url()}")
        print(shlex.join(router))
        print()
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    topo = _load(args)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    pids_path = run_dir / PIDS_FILE
    if pids_path.exists():
        running = [n for n, p in json.loads(pids_path.read_text()).items() if _alive(p)]
        if running:
            raise SystemExit(f"instances already running from {pids_path}: {running}")

    def start(name: str, argv: list[str], env: dict[str, str]) -> int:
        # C libraries (UCX's protocol tables) block-buffer stdout into the log file, and the
        # last block is lost when the engine stops; line buffering keeps them complete.
        if shutil.which("stdbuf"):
            argv = ["stdbuf", "-oL", "-eL", *argv]
        log = open(run_dir / f"{name}.log", "ab")
        (run_dir / f"{name}.cmd").write_text(
            " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
            + " " + shlex.join(argv) + "\n"
        )
        proc = subprocess.Popen(
            argv,
            env={**os.environ, **env},
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,  # own process group so `down` stops engine workers too
        )
        return proc.pid

    pids: dict[str, int] = {}
    for inst in _local_instances(topo, args.node):
        pids[inst.name] = start(inst.name, *build_command(topo, inst))
        print(f"started {inst.name} ({inst.role}) pid={pids[inst.name]} port={inst.port}")
    router = _local_router(topo, args.node)
    if router:
        pids["router"] = start("router", router, {})
        print(f"started router ({topo.router.kind}) pid={pids['router']} port={topo.router.port}")
    pids_path.write_text(json.dumps(pids, indent=2))
    return 0


def cmd_wait(args: argparse.Namespace) -> int:
    topo = _load(args)
    pending = topo.health_urls()
    pids: dict[str, int] = {}
    if args.run_dir:
        pids = json.loads((Path(args.run_dir) / PIDS_FILE).read_text())
    start = time.monotonic()
    deadline = start + args.timeout
    with httpx.Client(timeout=5.0) as client:
        while pending and time.monotonic() < deadline:
            dead = sorted(n for n, p in pids.items() if not _alive(p))
            if dead:
                print(f"exited before ready after {time.monotonic() - start:.0f}s: {dead}",
                      file=sys.stderr)
                return 1
            for name, url in list(pending.items()):
                try:
                    if client.get(url).status_code == 200:
                        print(f"ready {name} after {time.monotonic() - start:.0f}s")
                        del pending[name]
                except httpx.HTTPError:
                    pass
            if pending:
                time.sleep(args.interval)
    if pending:
        print(f"timed out waiting for: {sorted(pending)}", file=sys.stderr)
        return 1
    return 0


def cmd_down(args: argparse.Namespace) -> int:
    pids_path = Path(args.run_dir) / PIDS_FILE
    if not pids_path.exists():
        print(f"nothing to stop ({pids_path} missing)")
        return 0
    pids: dict[str, int] = json.loads(pids_path.read_text())
    for name, pid in pids.items():
        if _alive(pid):
            os.killpg(pid, signal.SIGTERM)
            print(f"sent SIGTERM to {name} (pgid {pid})")
    deadline = time.monotonic() + args.grace
    while time.monotonic() < deadline and any(_alive(p) for p in pids.values()):
        time.sleep(0.5)
    for name, pid in pids.items():
        if _alive(pid):
            os.killpg(pid, signal.SIGKILL)
            print(f"sent SIGKILL to {name} (pgid {pid})")
    pids_path.unlink()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-launch", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    def topo_args(p: argparse.ArgumentParser) -> None:
        p.add_argument("topology")
        p.add_argument("--model", help="override the topology's model")
        p.add_argument("--kv-buffer-device", choices=["cuda", "cpu"],
                       help="override kv_transfer.buffer_device")

    p = sub.add_parser("render", help="print the commands without running them")
    topo_args(p)
    p.add_argument("--node")
    p.set_defaults(func=cmd_render)

    p = sub.add_parser("up", help="start this node's instances in the background")
    topo_args(p)
    p.add_argument("--node")
    p.add_argument("--run-dir", required=True)
    p.set_defaults(func=cmd_up)

    p = sub.add_parser("wait", help="poll /health of every instance in the topology")
    topo_args(p)
    p.add_argument("--timeout", type=float, default=900)
    p.add_argument("--interval", type=float, default=2)
    p.add_argument("--run-dir", help="also fail as soon as a process `up` started there exits")
    p.set_defaults(func=cmd_wait)

    p = sub.add_parser("down", help="stop instances started by `up`")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--grace", type=float, default=30)
    p.set_defaults(func=cmd_down)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
