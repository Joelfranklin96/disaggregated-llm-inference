"""Budget-guarded RunPod pod lifecycle (REST API v2) for the pinned vLLM image.

    pdcluster-runpod create --phase 1 --hours 1.25 --max-rate 0.40        # dry run only
    pdcluster-runpod create --phase 1 --hours 1.25 --max-rate 0.40 --yes  # rents the pod
    pdcluster-runpod status POD_ID
    pdcluster-runpod terminate POD_ID                                      # delete, record cost

Safety: creation is refused if max_rate * hours would break the budget (see costs.py); the pod
gets a server-side stopAt deadline; a pod whose actual rate exceeds --max-rate is deleted at
once. Requires RUNPOD_API_KEY locally and an SSH public key registered in the RunPod account.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

import httpx

from pdcluster import costs

API = "https://api.runpod.io/v2"
ROOT = Path(__file__).resolve().parents[2]
VERSIONS_ENV = ROOT / "configs" / "versions.env"
POD_RECORDS = ROOT / "runs" / "pods"

# The vLLM image's ENTRYPOINT is `vllm serve`; replace it with a shell that starts sshd from the
# PUBLIC_KEY RunPod injects, exports the container env to SSH sessions, and idles.
BOOTSTRAP = r"""
set -e
if [ -n "${PUBLIC_KEY:-}" ]; then
  command -v sshd >/dev/null || { apt-get update -qq &&
    DEBIAN_FRONTEND=noninteractive apt-get install -y -qq openssh-server >/dev/null; }
  mkdir -p /root/.ssh /run/sshd && chmod 700 /root/.ssh
  echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys
  ssh-keygen -A && /usr/sbin/sshd
fi
export -p | grep -vE ' (PUBLIC_KEY|PWD|OLDPWD|SHLVL|HOSTNAME|_)=' > /etc/profile.d/10-pod-env.sh
{ echo '. /etc/profile.d/10-pod-env.sh'; cat /root/.bashrc 2>/dev/null; } > /tmp/bashrc
mv /tmp/bashrc /root/.bashrc
echo "bootstrap done"
sleep infinity
""".strip()


def read_env_file(path: Path = VERSIONS_ENV) -> dict[str, str]:
    out = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            out[key] = value
    return out


def utc_now() -> dt.datetime:
    return dt.datetime.now(dt.timezone.utc)


def parse_time(value: str) -> dt.datetime:
    return dt.datetime.fromisoformat(value.replace("Z", "+00:00"))


def pod_body(*, name: str, image: str, gpu_type: str, gpu_count: int, hours: float,
             cloud: str = "COMMUNITY", disk_gb: int = 40, min_cuda: str = "13.0",
             hf_secret: str | None = "hf_token", now: dt.datetime | None = None) -> dict:
    stop_at = (now or utc_now()) + dt.timedelta(hours=hours)
    env = {"HF_TOKEN": f"{{{{ RUNPOD_SECRET_{hf_secret} }}}}"} if hf_secret else {}
    return {
        "name": name,
        "image": image,
        "cloud": cloud,
        "gpu": {"id": gpu_type, "count": gpu_count, "minCudaVersion": min_cuda},
        "disk": disk_gb,
        "ports": ["22/tcp"],
        "startSsh": True,
        "env": env,
        "entrypoint": ["/bin/bash", "-c"],
        "cmd": [BOOTSTRAP],
        "stopAt": stop_at.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def billed_hours(pod: dict, now: dt.datetime | None = None) -> float:
    """Conservative: from creation to now (or stop deadline, if it has passed)."""
    end = now or utc_now()
    if pod.get("stopAt"):
        end = min(end, parse_time(pod["stopAt"]))
    return max(0.0, (end - parse_time(pod["createdAt"])).total_seconds() / 3600)


class Client:
    def __init__(self, api_key: str | None = None):
        key = api_key or os.environ.get("RUNPOD_API_KEY")
        if not key:
            raise SystemExit("RUNPOD_API_KEY is not set")
        self.http = httpx.Client(base_url=API, timeout=30,
                                 headers={"Authorization": f"Bearer {key}"})

    def request(self, method: str, path: str, **kw) -> dict:
        resp = self.http.request(method, path, **kw)
        if resp.status_code >= 400:
            raise SystemExit(f"RunPod {method} {path} -> {resp.status_code}: {resp.text}")
        return resp.json() if resp.content else {}


def ssh_command(pod: dict) -> str | None:
    ssh = pod.get("ssh") or {}
    direct = ssh.get("direct") or {}
    return direct.get("command")


def cmd_create(args: argparse.Namespace) -> int:
    image = args.image or read_env_file()["VLLM_IMAGE"]
    body = pod_body(name=args.name or f"pdcluster-phase{args.phase}", image=image,
                    gpu_type=args.gpu, gpu_count=args.count, hours=args.hours, cloud=args.cloud,
                    disk_gb=args.disk, min_cuda=args.min_cuda, hf_secret=args.hf_secret)
    code, msg = costs.check(costs.total_spent(costs.read_ledger(args.ledger)),
                            args.max_rate * args.hours)
    print(msg)
    if code:
        return code
    if not args.yes:
        shown = {**body, "cmd": ["<bootstrap: sshd from PUBLIC_KEY, export env, sleep>"]}
        print(json.dumps(shown, indent=2))
        print("dry run: re-run with --yes to rent this pod")
        return 0

    client = Client()
    pod = client.request("POST", "/pods", json=body)
    pod_id = pod["id"]
    rate = float(pod.get("cost") or 0)
    print(f"created {pod_id}: {args.count}x {args.gpu} at ${rate:.3f}/hr, stopAt {body['stopAt']}")
    POD_RECORDS.mkdir(parents=True, exist_ok=True)
    (POD_RECORDS / f"{pod_id}.json").write_text(json.dumps(
        {"phase": args.phase, "resource": f"{args.count}x {args.gpu}", "create": pod}, indent=2))
    if rate > args.max_rate:
        print(f"rate ${rate:.3f}/hr exceeds --max-rate ${args.max_rate:.3f}; terminating")
        return cmd_terminate(argparse.Namespace(pod_id=pod_id, ledger=args.ledger,
                                                phase=None, hours=None))

    deadline = time.monotonic() + args.wait
    while time.monotonic() < deadline:
        pod = client.request("GET", f"/pods/{pod_id}")
        if pod.get("status") == "RUNNING" and ssh_command(pod):
            print(f"ready: {ssh_command(pod)}")
            return 0
        time.sleep(10)
    print(f"pod {pod_id} not reachable after {args.wait}s (status {pod.get('status')}); "
          f"inspect with `status`, or `terminate` it", file=sys.stderr)
    return 1


def cmd_status(args: argparse.Namespace) -> int:
    pod = Client().request("GET", f"/pods/{args.pod_id}")
    keys = ("id", "name", "status", "cost", "gpu", "cudaVersion", "createdAt", "stopAt")
    print(json.dumps({k: pod.get(k) for k in keys}, indent=2))
    print(f"ssh: {ssh_command(pod)}")
    print(f"hours so far: {billed_hours(pod):.2f}")
    return 0


def cmd_terminate(args: argparse.Namespace) -> int:
    client = Client()
    pod = client.request("GET", f"/pods/{args.pod_id}")
    client.request("DELETE", f"/pods/{args.pod_id}")
    print(f"terminated {args.pod_id}")
    record_path = POD_RECORDS / f"{args.pod_id}.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {}
    hours = args.hours if args.hours is not None else billed_hours(pod)
    gpu = pod.get("gpu") or {}
    return costs.main([
        "--ledger", str(args.ledger), "add",
        "--phase", str(args.phase or record.get("phase", "?")),
        "--provider", "runpod",
        "--resource", record.get("resource", f"{gpu.get('count', '?')}x {gpu.get('id', '?')}"),
        "--rate", str(pod.get("cost") or 0), "--hours", f"{hours:.4f}",
        "--notes", f"pod {args.pod_id}; reconcile with billing page",
    ])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-runpod", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ledger", type=Path, default=costs.DEFAULT_LEDGER)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("create", help="rent a pod (dry run unless --yes)")
    p.add_argument("--phase", required=True)
    p.add_argument("--hours", type=float, required=True, help="server-side stop deadline")
    p.add_argument("--max-rate", type=float, required=True,
                   help="USD/hr ceiling for the whole pod; used for the budget check")
    p.add_argument("--gpu", default="NVIDIA RTX A5000")
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--cloud", choices=["COMMUNITY", "SECURE"], default="COMMUNITY")
    p.add_argument("--disk", type=int, default=40, help="container disk GB")
    p.add_argument("--min-cuda", default="13.0", help="host CUDA (driver) floor for the image")
    p.add_argument("--image", help="default: VLLM_IMAGE from configs/versions.env")
    p.add_argument("--hf-secret", default="hf_token",
                   help="RunPod secret holding the HF token ('' to skip)")
    p.add_argument("--name")
    p.add_argument("--wait", type=float, default=900, help="seconds to wait for SSH")
    p.add_argument("--yes", action="store_true")
    p.set_defaults(func=cmd_create)

    p = sub.add_parser("status")
    p.add_argument("pod_id")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("terminate", help="delete the pod and record its cost in the ledger")
    p.add_argument("pod_id")
    p.add_argument("--phase")
    p.add_argument("--hours", type=float, help="override billed hours")
    p.set_defaults(func=cmd_terminate)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
