"""Benchmark sweeps: `vllm bench serve` over workloads x request rates, with engine metrics.

For each (workload, rate) point, against the topology's target (router or aggregated engine):
  1. reset every engine's prefix cache (the same prompts are reused at every rate),
  2. snapshot every engine's /metrics and start sampling its gauges,
  3. run `vllm bench serve`, which writes bench.json (client-side TTFT, ITL, throughput),
  4. snapshot again and write engine_metrics.json (server-side deltas, NIXL transfers),
  5. write summary.json: bench.json's scalars plus the point's parameters and KV-transfer
     numbers, in the format `vllm bench sweep plot` reads.
Points that already have a summary.json are skipped, so an interrupted sweep can be rerun.

Request rates come from the workloads file, from --rates, or from a plan. `plan` derives one
from a capacity probe (a rate=inf run): fractions of the measured saturation throughput, with
enough prompts per point for a fixed duration. With --limit, rates far above a second
topology's capacity are replaced by points that topology can sustain, so a slower topology
can be swept at the faster one's rates without hour-long points.

    pdcluster-bench run configs/topologies/mock_1p1d.yaml --out runs/bench/mock -w prefill_heavy
    pdcluster-bench summarize runs/bench/mock
    pdcluster-bench run TOPO --out runs/x/probe --rates inf --num-prompts 64
    pdcluster-bench plan runs/x/probe --out runs/x/plan.json
    pdcluster-bench run TOPO --out runs/x/sweep --plan runs/x/plan.json
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import yaml

from pdcluster import metrics
from pdcluster.topology import Topology, load_topology

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WORKLOADS = ROOT / "configs/workloads.yaml"
VLLM_CPU = ROOT / "scripts/vllm_cpu.sh"


@dataclass
class Workload:
    name: str
    args: list[str]
    num_prompts: int
    rates: list[float]
    dataset: dict[str, str] | None = None


def load_workloads(path: str | Path) -> tuple[list[str], dict[str, Workload]]:
    raw = yaml.safe_load(Path(path).read_text())
    datasets = raw.get("datasets", {})
    workloads = {}
    for name, w in raw["workloads"].items():
        ds = w.get("dataset")
        if ds is not None and ds not in datasets:
            raise ValueError(f"workload {name}: unknown dataset {ds!r}")
        workloads[name] = Workload(
            name=name,
            args=[str(a) for a in w.get("args", [])],
            num_prompts=int(w.get("num_prompts", 100)),
            rates=[float(r) for r in w.get("rates", ["inf"])],
            dataset=datasets[ds] if ds else None,
        )
    return [str(a) for a in raw.get("common_args", [])], workloads


def fmt_rate(rate: float) -> str:
    return "inf" if math.isinf(rate) else f"{rate:g}"


def parse_rates(text: str) -> list[float]:
    return [float(r) for r in text.split(",")]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def dataset_path(spec: dict[str, str]) -> Path:
    path = Path(spec["path"])
    return path if path.is_absolute() else ROOT / path


def ensure_dataset(spec: dict[str, str]) -> Path:
    """Download the dataset file if missing, and verify its checksum."""
    path = dataset_path(spec)
    if path.exists() and _sha256(path) == spec["sha256"]:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    print(f"downloading {spec['url']} -> {path}", flush=True)
    with httpx.stream("GET", spec["url"], follow_redirects=True, timeout=60) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as f:
            for chunk in resp.iter_bytes(1 << 20):
                f.write(chunk)
    digest = _sha256(tmp)
    if digest != spec["sha256"]:
        tmp.unlink()
        raise SystemExit(f"{path.name}: sha256 {digest} != expected {spec['sha256']}")
    tmp.replace(path)
    return path


def default_bench_cmd() -> list[str]:
    """`vllm` where it is installed (GPU hosts); otherwise vLLM's CPU image via Docker."""
    if shutil.which("vllm"):
        return ["vllm", "bench", "serve"]
    return [str(VLLM_CPU), "bench", "serve"]


def revision() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        rev = ROOT / "REVISION"  # written by scripts/remote.sh push (no .git on GPU hosts)
        return rev.read_text().strip() if rev.exists() else "unknown"


def bench_argv(
    bench_cmd: list[str],
    topo: Topology,
    target: str,
    workload: Workload,
    common_args: list[str],
    rate: float,
    num_prompts: int,
    *,
    result_dir: Path | None,
    data: Path | None = None,
    max_concurrency: int | None = None,
    extra: list[str] | None = None,
    meta: dict[str, Any] | None = None,
) -> list[str]:
    argv = [*bench_cmd, "--base-url", target, "--model", topo.model,
            "--tokenizer", topo.tokenizer, *common_args, *workload.args]
    if data is not None:
        argv += ["--dataset-path", str(data)]
    argv += ["--num-prompts", str(num_prompts), "--request-rate", fmt_rate(rate)]
    if max_concurrency:
        argv += ["--max-concurrency", str(max_concurrency)]
    argv += extra or []
    if result_dir is not None:
        argv += ["--save-result", "--save-detailed", "--result-dir", str(result_dir),
                 "--result-filename", "bench.json", "--label", workload.name]
        if meta:
            argv += ["--metadata", *(f"{k}={v}" for k, v in meta.items())]
    return argv + ["--disable-tqdm"]


def run_logged(argv: list[str], log_path: Path) -> int:
    print("$ " + shlex.join(argv), flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log, subprocess.Popen(
        argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=ROOT
    ) as proc:
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            log.write(line)
    return proc.returncode


def reset_prefix_caches(client: httpx.Client, topo: Topology) -> None:
    for inst in topo.instances:
        resp = client.post(f"{topo.base_url(inst)}/reset_prefix_cache")
        if resp.status_code != 200:
            raise SystemExit(
                f"{inst.name}: POST /reset_prefix_cache returned {resp.status_code}. vLLM only "
                "serves it with VLLM_SERVER_DEV_MODE=1 (set it in the topology env), or pass "
                "--no-reset-cache to accept prefix-cache hits across points.")


def engine_metrics(topo: Topology, before: dict[str, str], after: dict[str, str],
                   gauges: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for inst in topo.instances:
        delta = metrics.diff(metrics.parse(before[inst.name]), metrics.parse(after[inst.name]))
        out[inst.name] = {
            "role": inst.role,
            "kv_transfer": metrics.kv_transfer_summary(delta),
            "counters": {k: v for k, v in delta["counters"].items() if v},
            "histograms": {k: metrics.summarize_histogram(h)
                           for k, h in delta["histograms"].items() if h["count"]},
            "gauges": gauges.get(inst.name, {}),
            "_delta": delta,
        }
    return out


def headline(topo: Topology, engines: dict[str, Any]) -> dict[str, Any]:
    """Point-level server-side numbers: KV transfers over all engines, peak queue and KV usage."""
    combined: metrics.Snapshot = {"counters": {}, "gauges": {}, "histograms": {}}
    for name, e in engines.items():
        for part in ("counters", "histograms"):
            # key stays "<metric>{labels}@<instance>", so metrics.select still matches the name
            combined[part].update({f"{k}@{name}": v for k, v in e["_delta"][part].items()})
    out: dict[str, Any] = {}
    kv = metrics.kv_transfer_summary(combined)
    if kv is not None:
        out.update({f"kv_{k}": v for k, v in kv.items()})
    for role in ("prefill", "decode", "aggregated"):
        members = [e for e in engines.values() if e["role"] == role]
        if not members:
            continue
        for gauge, label in (("vllm:num_requests_waiting", "max_waiting"),
                             ("vllm:kv_cache_usage_perc", "max_kv_usage")):
            peaks = [g["max"] for e in members for k, g in e["gauges"].items()
                     if k.split("{", 1)[0] == gauge]
            if peaks:
                out[f"{role}_{label}"] = max(peaks)
    return out


def run_point(client: httpx.Client, topo: Topology, argv: list[str], point_dir: Path,
              params: dict[str, Any], *, reset_cache: bool, sample_interval: float) -> bool:
    point_dir.mkdir(parents=True, exist_ok=True)
    urls = {i.name: f"{topo.base_url(i)}/metrics" for i in topo.instances}
    if reset_cache:
        reset_prefix_caches(client, topo)
    before = metrics.scrape(client, urls)
    sampler = metrics.GaugeSampler(urls, sample_interval)
    sampler.start()
    started = time.time()
    try:
        returncode = run_logged(argv, point_dir / "bench.log")
    finally:
        gauges = sampler.stop()
    after = metrics.scrape(client, urls)

    raw = point_dir / "raw_metrics"
    raw.mkdir(exist_ok=True)
    for name in urls:
        (raw / f"{name}.before.prom").write_text(before[name])
        (raw / f"{name}.after.prom").write_text(after[name])
    engines = engine_metrics(topo, before, after, gauges)
    point = {"started": started, "finished": time.time(), "returncode": returncode, **params}
    (point_dir / "engine_metrics.json").write_text(json.dumps(
        {"point": point,
         "engines": {n: {k: v for k, v in e.items() if k != "_delta"} for n, e in engines.items()}},
        indent=2))

    bench_file = point_dir / "bench.json"
    if returncode != 0 or not bench_file.exists():
        (point_dir / "failure.json").write_text(json.dumps(point, indent=2))
        reason = f"exit {returncode}" if returncode else f"no {bench_file.name} written"
        print(f"FAILED point {params} ({reason}); see {point_dir / 'bench.log'}")
        return False
    bench = json.loads(bench_file.read_text())
    record = {k: v for k, v in bench.items() if not isinstance(v, (list, dict))}
    record.update(params)
    record.update(headline(topo, engines))
    (point_dir / "summary.json").write_text(json.dumps([record], indent=2))
    return True


def cmd_run(args: argparse.Namespace) -> int:
    topo = load_topology(args.topology, model=args.model, kv_buffer_device=args.kv_buffer_device)
    common_args, workloads = load_workloads(args.workloads)
    plan = None
    if args.plan:
        if args.rates or args.num_prompts:
            raise SystemExit("--plan sets rates and prompt counts; drop --rates/--num-prompts")
        plan = json.loads(Path(args.plan).read_text())["workloads"]
    names = args.workload or (list(plan) if plan is not None else list(workloads))
    unknown = sorted(set(names) - set(workloads))
    if unknown:
        raise SystemExit(f"unknown workloads {unknown}; known: {sorted(workloads)}")
    target = args.target or topo.target_url()
    bench_cmd = shlex.split(args.bench_cmd) if args.bench_cmd else default_bench_cmd()
    out = Path(args.out).resolve()
    pd = bool(topo.by_role("decode"))
    base = {
        "topology": topo.name,
        "engine": topo.engine,
        "model": topo.model,
        "mode": "disaggregated" if pd else "aggregated",
        # Non-null so `vllm bench sweep plot --curve-by ...,kv_buffer_device` keeps aggregated rows.
        "kv_buffer_device": topo.kv_buffer_device if pd and topo.engine == "vllm" else "none",
        "num_prefill": len(topo.by_role("prefill")),
        "num_decode": len(topo.by_role("decode")),
        "num_aggregated": len(topo.by_role("aggregated")),
        "revision": revision(),
    }
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=True)
        (out / "sweep.json").write_text(json.dumps({
            **base, "topology_file": args.topology, "target": target, "bench_cmd": bench_cmd,
            "workloads_file": str(args.workloads), "workloads": names,
            "invoked": datetime.now(timezone.utc).isoformat(), "argv": sys.argv,
        }, indent=2))

    def argv_for(w: Workload, data: Path | None, rate: float, prompts: int,
                 result_dir: Path | None, **kwargs: Any) -> list[str]:
        return bench_argv(bench_cmd, topo, target, w, common_args, rate, prompts,
                          result_dir=result_dir, data=data,
                          max_concurrency=args.max_concurrency, **kwargs)

    failures = 0
    with httpx.Client(timeout=30) as client:
        for name in names:
            w = workloads[name]
            if plan is not None:
                if name not in plan:
                    print(f"skip {name} (not in plan {args.plan})")
                    continue
                points = [(float(p["rate"]), int(p["num_prompts"])) for p in plan[name]]
            else:
                n = args.num_prompts or w.num_prompts
                points = [(r, n) for r in args.rates or w.rates]
            pending = [(r, n) for r, n in points
                       if not (out / name / f"rate={fmt_rate(r)}" / "summary.json").exists()]
            for r, _ in sorted(set(points) - set(pending)):
                print(f"skip {name} rate={fmt_rate(r)} (summary.json exists)")
            if not pending:
                continue
            data = None
            if w.dataset:
                data = dataset_path(w.dataset) if args.dry_run else ensure_dataset(w.dataset)

            if args.warmup_prompts:
                # different seed: warm the engines without caching the measured prompts
                warm = argv_for(w, data, float("inf"), args.warmup_prompts, None,
                                extra=["--seed", "1"])
                if args.dry_run:
                    print("$ " + shlex.join(warm))
                elif run_logged(warm, out / name / "warmup.log") != 0:
                    print(f"warmup for {name} failed; see {out / name / 'warmup.log'}")
                    failures += len(pending)
                    continue
            for rate, n in pending:
                params = {**base, "workload": name, "request_rate": rate, "num_prompts": n,
                          "max_concurrency": args.max_concurrency}
                meta = {k: base[k] for k in ("topology", "mode", "revision")} | {"workload": name}
                point_dir = out / name / f"rate={fmt_rate(rate)}"
                argv = argv_for(w, data, rate, n, point_dir, meta=meta)
                if args.dry_run:
                    print("$ " + shlex.join(argv))
                    continue
                ok = run_point(client, topo, argv, point_dir, params,
                               reset_cache=not args.no_reset_cache,
                               sample_interval=args.sample_interval)
                failures += not ok
    if not args.dry_run:
        print_table(write_summary(out))
    if failures:
        print(f"{failures} point(s) failed")
    return 1 if failures else 0


COLUMNS = [
    ("workload", "workload", "{}"),
    ("rate", "request_rate", "{:g}"),
    ("ok", "completed", "{}"),
    ("fail", "failed", "{}"),
    ("req/s", "request_throughput", "{:.2f}"),
    ("out tok/s", "output_throughput", "{:.0f}"),
    ("TTFT p50", "median_ttft_ms", "{:.1f}"),
    ("TTFT p99", "p99_ttft_ms", "{:.1f}"),
    ("ITL p50", "median_itl_ms", "{:.1f}"),
    ("ITL p99", "p99_itl_ms", "{:.1f}"),
    ("E2E p50", "median_e2el_ms", "{:.0f}"),
    ("KV xfers", "kv_transfers", "{:.0f}"),
    ("KV ms", "kv_mean_ms", "{:.2f}"),
    ("KV MB/s", "kv_mb_per_s", "{:.0f}"),
]


def collect(out: Path) -> list[dict[str, Any]]:
    records = []
    for path in out.rglob("summary.json"):
        records.extend(json.loads(path.read_text()))
    return sorted(records, key=lambda r: (str(r.get("workload")), float(r.get("request_rate", 0))))


def write_summary(out: Path) -> list[dict[str, Any]]:
    """summary.csv with every scalar of every point, one row per point."""
    records = collect(out)
    if records:
        keys = list(dict.fromkeys(k for r in records for k in r))
        with (out / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(records)
    return records


def print_table(records: list[dict[str, Any]]) -> None:
    def cell(fmt: str, value: Any) -> str:
        if value is None:
            return "-"
        try:
            return fmt.format(value)
        except (ValueError, TypeError):
            return str(value)

    rows = [[h for h, _, _ in COLUMNS]]
    rows += [[cell(fmt, r.get(key)) for _, key, fmt in COLUMNS] for r in records]
    widths = [max(len(row[i]) for row in rows) for i in range(len(COLUMNS))]
    for row in rows:
        print("  ".join(c.rjust(w) for c, w in zip(row, widths, strict=True)))


def cmd_summarize(args: argparse.Namespace) -> int:
    records = write_summary(Path(args.dir))
    if not records:
        print(f"no summary.json under {args.dir}")
        return 1
    print_table(records)
    return 0


def probe_capacity(probe_dir: Path) -> dict[str, float]:
    """Saturation throughput (req/s) per workload, from the rate=inf points of a probe run."""
    return {r["workload"]: float(r["request_throughput"]) for r in collect(probe_dir)
            if math.isinf(float(r["request_rate"])) and r.get("request_throughput")}


def _round_rate(rate: float) -> float:
    return float(f"{rate:.3g}")


def plan_points(capacity: float, fractions: list[float], seconds: float, min_prompts: int,
                max_prompts: int, limit: float | None = None,
                limit_factor: float = 1.25) -> list[dict[str, Any]]:
    """Rates at fractions of ``capacity``, each with about ``seconds`` worth of prompts.

    With ``limit`` (another topology's capacity), rates above ``limit_factor * limit`` are
    dropped and replaced by the limit itself, plus lower points if fewer than three remain.
    """
    rates = [_round_rate(f * capacity) for f in fractions]
    if limit is not None:
        kept = [r for r in rates if r <= limit_factor * limit]
        if len(kept) < len(rates):
            kept.append(_round_rate(limit))
        for f in (0.5, 0.25):
            if len(set(kept)) >= 3:
                break
            kept.append(_round_rate(f * limit))
        rates = kept
    return [{"rate": r, "num_prompts": min(max_prompts, max(min_prompts, round(r * seconds)))}
            for r in sorted(set(rates))]


def cmd_plan(args: argparse.Namespace) -> int:
    caps = probe_capacity(Path(args.probe))
    limits = probe_capacity(Path(args.limit)) if args.limit else {}
    if not caps and not limits:
        raise SystemExit(f"no rate=inf points under {args.probe}")
    kwargs = {"fractions": args.fractions, "seconds": args.seconds,
              "min_prompts": args.min_prompts, "max_prompts": args.max_prompts}
    planned: dict[str, list[dict[str, Any]]] = {}
    for name in sorted(set(caps) | set(limits)):
        if args.limit and name not in limits:
            print(f"skip {name}: no capacity in {args.limit}")
        elif name not in caps:
            planned[name] = plan_points(limits[name], **kwargs)
        else:
            planned[name] = plan_points(caps[name], **kwargs, limit=limits.get(name),
                                        limit_factor=args.limit_factor)
    plan = {"probe": str(args.probe), "capacity": caps, "limit": args.limit,
            "limit_capacity": limits, "seconds_per_point": args.seconds, "workloads": planned}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(plan, indent=2))
    for name, points in planned.items():
        cap = f"capacity {caps[name]:.3g} req/s" if name in caps else "no own probe"
        if name in limits:
            cap += f", limit {limits[name]:.3g} req/s"
        print(f"{name} ({cap}): " + ", ".join(
            f"{fmt_rate(p['rate'])} req/s x {p['num_prompts']}" for p in points))
    return 0


def cmd_fetch(args: argparse.Namespace) -> int:
    _, workloads = load_workloads(args.workloads)
    for w in workloads.values():
        if w.dataset:
            print(ensure_dataset(w.dataset))
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-bench", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="sweep workloads x request rates against a running topology")
    p.add_argument("topology")
    p.add_argument("--out", required=True, help="sweep directory (points are skipped if done)")
    p.add_argument("--workloads", default=str(DEFAULT_WORKLOADS))
    p.add_argument("-w", "--workload", action="append",
                   help="workload name, repeatable (default: all in the workloads file)")
    p.add_argument("--rates", type=parse_rates, help="comma-separated req/s, e.g. 1,2,4,inf")
    p.add_argument("--num-prompts", type=int)
    p.add_argument("--plan", help="rates and prompt counts per workload, from `plan`")
    p.add_argument("--max-concurrency", type=int)
    p.add_argument("--warmup-prompts", type=int, default=8,
                   help="unmeasured requests per workload before its first point (0: none)")
    p.add_argument("--sample-interval", type=float, default=1.0, help="gauge sampling period, s")
    p.add_argument("--target", help="override the request URL (default: router or engine)")
    p.add_argument("--bench-cmd", help="default: `vllm bench serve` or the Docker wrapper")
    p.add_argument("--model", help="override the topology's model (as given to the launcher)")
    p.add_argument("--kv-buffer-device", choices=["cuda", "cpu"])
    p.add_argument("--no-reset-cache", action="store_true",
                   help="do not reset prefix caches between points")
    p.add_argument("--dry-run", action="store_true", help="print the bench commands only")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("summarize", help="tabulate a sweep directory and write summary.csv")
    p.add_argument("dir")
    p.set_defaults(func=cmd_summarize)

    p = sub.add_parser("plan", help="rates per workload from a rate=inf capacity probe")
    p.add_argument("probe", help="sweep directory of the probe run")
    p.add_argument("--out", required=True, help="plan file for `run --plan`")
    p.add_argument("--fractions", type=parse_rates, default=[0.25, 0.5, 0.75, 1.0],
                   help="rates as fractions of the probed capacity")
    p.add_argument("--seconds", type=float, default=60, help="target arrival time per point")
    p.add_argument("--min-prompts", type=int, default=40)
    p.add_argument("--max-prompts", type=int, default=600)
    p.add_argument("--limit", help="probe of a slower topology that will run this plan")
    p.add_argument("--limit-factor", type=float, default=1.25,
                   help="keep rates up to this multiple of the --limit capacity")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("fetch", help="download and verify the workloads' datasets")
    p.add_argument("--workloads", default=str(DEFAULT_WORKLOADS))
    p.set_defaults(func=cmd_fetch)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
