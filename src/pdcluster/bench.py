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
can be swept at the faster one's rates without hour-long points. `plan` also accepts an earlier
plan.json in place of a probe, to reuse the capacities (and so the rates) it recorded.
`repeats` gives the spread of points measured more than once (separate --out directories).

    pdcluster-bench run configs/topologies/mock_1p1d.yaml --out runs/bench/mock -w prefill_heavy
    pdcluster-bench summarize runs/bench/mock
    pdcluster-bench run TOPO --out runs/x/probe --rates inf --num-prompts 64
    pdcluster-bench plan runs/x/probe --out runs/x/plan.json
    pdcluster-bench run TOPO --out runs/x/sweep --plan runs/x/plan.json

`goodput` scores finished sweeps against latency SLOs (TTFT and per-token timing) from the
per-request lists in each bench.json, and `goodput-plot` draws the result (needs matplotlib):

    pdcluster-bench goodput runs/phase3-SESSION --out results/phase4
    VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench goodput-plot results/phase4

`sweep-plot` draws latency vs offered rate per workload and configuration with
`vllm bench sweep plot`, from staged copies of the sweep points' summary.json:

    VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench sweep-plot \
        runs/SESSION/Llama-3.1-8B-Instruct --out results/phaseN/Llama-3.1-8B-Instruct
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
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
    """Saturation throughput (req/s) per workload, from the rate=inf points of a probe run.

    A plan.json instead of a probe directory gives the capacities that plan recorded, so a
    later session can reuse an earlier session's rates without probing again.
    """
    if probe_dir.is_file():
        return {k: float(v) for k, v in json.loads(probe_dir.read_text())["capacity"].items()}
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


# --- repeatability ----------------------------------------------------------------------

STALL_MS = 100.0  # Phase 3's stall criterion: a request with an inter-token gap above this
REPEAT_METRICS = [("req/s", "request_throughput"), ("TTFT p50", "median_ttft_ms"),
                  ("TTFT p99", "p99_ttft_ms"), ("ITL p99", "p99_itl_ms"),
                  ("stall share", "stall_share")]


def stall_share(bench: dict[str, Any], threshold_ms: float = STALL_MS) -> float | None:
    """Share of successful requests with at least one inter-token gap above the threshold."""
    errors = bench.get("errors") or [""] * len(bench["itls"])
    gaps = [g for g, err in zip(bench["itls"], errors, strict=True) if not err]
    if not gaps:
        return None
    return sum(1 for g in gaps if g and 1000 * max(g) > threshold_ms) / len(gaps)


def repeat_stats(dirs: list[Path]) -> list[dict[str, Any]]:
    """Mean, standard deviation and coefficient of variation per point measured 2+ times."""
    groups: dict[tuple[str, str, str, float], list[dict[str, Any]]] = defaultdict(list)
    for d in dirs:
        for path in d.rglob("summary.json"):
            rec = json.loads(path.read_text())[0]
            bench_file = path.parent / "bench.json"
            if bench_file.exists():
                rec["stall_share"] = stall_share(json.loads(bench_file.read_text()))
            key = (str(rec.get("model")), str(rec.get("topology")), str(rec["workload"]),
                   float(rec["request_rate"]))
            groups[key].append(rec)
    rows = []
    for (model, topo, workload, rate), recs in sorted(groups.items()):
        if len(recs) < 2:
            continue
        row: dict[str, Any] = {"model": model, "topology": topo, "workload": workload,
                               "rate": rate, "runs": len(recs),
                               "failed": sum(int(r.get("failed") or 0) for r in recs)}
        for _, key in REPEAT_METRICS:
            vals = [float(r[key]) for r in recs if r.get(key) is not None]
            mean = statistics.fmean(vals) if vals else None
            sd = statistics.stdev(vals) if len(vals) >= 2 else None
            row[f"{key}_mean"], row[f"{key}_sd"] = mean, sd
            row[f"{key}_cv"] = sd / mean if mean and sd is not None else None
        rows.append(row)
    return rows


def cmd_repeats(args: argparse.Namespace) -> int:
    rows = repeat_stats([Path(d) for d in args.dirs])
    if not rows:
        print(f"no point measured more than once under {args.dirs}")
        return 1
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_csv(Path(args.out), rows)
        print(f"wrote {args.out}")
    head = ["model", "topology", "workload", "rate", "runs", "failed",
            *(f"CV {label}" for label, _ in REPEAT_METRICS)]
    def pct(value: float | None) -> str:
        return "-" if value is None else f"{100 * value:.1f}%"

    table = [head] + [
        [r["model"].split("/")[-1], r["topology"], r["workload"], f"{r['rate']:g}",
         str(r["runs"]), str(r["failed"]), *(pct(r[f"{k}_cv"]) for _, k in REPEAT_METRICS)]
        for r in rows]
    widths = [max(len(row[i]) for row in table) for i in range(len(head))]
    for row in table:
        print("  ".join(c.rjust(w) for c, w in zip(row, widths, strict=True)))
    return 0


# --- balance across decoding engines ----------------------------------------------------

BALANCE_GAUGES = {"vllm:num_requests_running": "running", "vllm:num_requests_waiting": "waiting",
                  "vllm:kv_cache_usage_perc": "kv"}


def balance_units(engines: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Per decoding unit of one point: each decode instance, or each data-parallel engine of an
    aggregated instance (told apart by vLLM's `engine` label). Requests finished, preemptions,
    and the mean and peak of running requests, waiting requests and KV cache usage."""
    units: dict[str, dict[str, float]] = {}
    for name, e in engines.items():
        if e["role"] == "prefill":
            continue
        for part in ("counters", "gauges"):
            for key, value in e[part].items():
                metric, _, labels = key.partition("{")
                label = re.search(r'engine="([^"]*)"', labels)
                unit = name if e["role"] == "decode" or not label else f"{name}:{label[1]}"
                u = units.setdefault(unit, {"requests": 0.0, "preemptions": 0.0})
                if metric == "vllm:request_success_total":
                    u["requests"] += value
                elif metric == "vllm:num_preemptions_total":
                    u["preemptions"] += value
                elif part == "gauges" and metric in BALANCE_GAUGES:
                    short = BALANCE_GAUGES[metric]
                    u[f"{short}_mean"], u[f"{short}_max"] = value["mean"], value["max"]
    return units


def cmd_balance(args: argparse.Namespace) -> int:
    rows = []
    files = sorted({f.resolve() for d in args.dirs for f in Path(d).rglob("engine_metrics.json")})
    for f in files:
        d = json.loads(f.read_text())
        point = d["point"]
        for unit, u in balance_units(d["engines"]).items():
            rows.append({"dir": str(f.parent.parent.parent), "topology": point.get("topology"),
                         "workload": point.get("workload"), "rate": point.get("request_rate"),
                         "unit": unit, **{k: _g(v) for k, v in u.items()}})
    if not rows:
        raise SystemExit(f"no engine_metrics.json under {args.dirs}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_csv(Path(args.out), rows)
    points: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        points[(r["dir"], r["workload"], r["rate"])].append(r)

    def spread(group: list[dict[str, Any]], key: str, fmt: str) -> str:
        vals = [r[key] for r in group if r.get(key) is not None]
        return f"{fmt.format(min(vals))}-{fmt.format(max(vals))}" if vals else "-"

    print(f"{'point':58} {'units':>5} {'requests':>9} {'preempt':>9} {'mean running':>12} "
          f"{'peak KV use':>12}")
    for (directory, workload, rate), group in points.items():
        label = "/".join(Path(directory).parts[-2:]) + f"/{workload} rate={fmt_rate(float(rate))}"
        print(f"{label:58} {len(group):5} {spread(group, 'requests', '{:.0f}'):>9} "
              f"{spread(group, 'preemptions', '{:.0f}'):>9} "
              f"{spread(group, 'running_mean', '{:.1f}'):>12} "
              f"{spread(group, 'kv_max', '{:.0%}'):>12}")
    print("columns: lowest-highest over the decoding units of each point")
    return 0


# --- goodput under latency SLOs ---------------------------------------------------------

TTFT_SLOS_S = [0.25, 0.5, 1.0, 2.0, 5.0]
GAP_SLOS_MS = [25.0, 50.0, 100.0, 200.0]
SLO_SCALES = [1.5, 2.0, 3.0, 5.0, 10.0]
CRITERIA = ("tpot", "worst_gap")
TARGET = 0.9


@dataclass
class Point:
    """One sweep point's per-request latencies in seconds (inf for failed requests)."""

    model: str
    config: str
    mode: str
    workload: str
    rate: float
    duration: float
    throughput: float
    ttft: list[float]
    tpot: list[float]
    worst_gap: list[float]
    median_gap: float | None


def load_point(path: Path) -> Point:
    """A bench.json at <config>/<sweep dir>/<workload>/rate=<r>/, scored as <config>."""
    d = json.loads(path.read_text())
    errors = d.get("errors") or [""] * len(d["ttfts"])
    ttft, tpot, worst, gaps = [], [], [], []
    for t, e2e, n, itl, err in zip(d["ttfts"], d["latencies"], d["output_lens"], d["itls"],
                                   errors, strict=True):
        if err:
            ttft.append(math.inf)
            tpot.append(math.inf)
            worst.append(math.inf)
            continue
        ttft.append(t)
        # vLLM's TPOT, as in `vllm bench serve --goodput` (0 for a single token). A streamed
        # chunk can carry several tokens, so the mean of itls is not always the TPOT.
        tpot.append((e2e - t) / (n - 1) if n > 1 else 0.0)
        worst.append(max(itl, default=0.0))
        gaps += itl
    return Point(model=d["model_id"], config=path.parents[3].name, mode=d.get("mode", ""),
                 workload=d.get("workload") or d["label"], rate=float(d["request_rate"]),
                 duration=float(d["duration"]), throughput=float(d["request_throughput"]),
                 ttft=ttft, tpot=tpot, worst_gap=worst,
                 median_gap=statistics.median(gaps) if gaps else None)


def find_points(dirs: list[str]) -> tuple[list[Point], int]:
    """Sweep points under ``dirs``, and how many rate=inf capacity probes were left out."""
    points, probes = [], 0
    for f in sorted({f.resolve() for d in dirs for f in Path(d).rglob("bench.json")}):
        p = load_point(f)
        if math.isinf(p.rate):
            probes += 1
        else:
            points.append(p)
    dups = [k for k, n in Counter((p.model, p.config, p.workload, p.rate)
                                  for p in points).items() if n > 1]
    if dups:
        raise SystemExit(f"several points for {dups[0]}: repeats need their own <config> directory")
    return points, probes


def slo_grids(points: list[Point]) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Per (model, workload): the absolute grid, plus multiples of the unloaded TTFT and
    inter-token gap (medians at the lowest-rate aggregated point) if there is one."""
    grids = {}
    for key in sorted({(p.model, p.workload) for p in points}):
        slos: list[dict[str, Any]] = [
            {"grid": "absolute", "ttft_s": t, "gap_s": g / 1000, "ttft_x": None, "gap_x": None}
            for t in TTFT_SLOS_S for g in GAP_SLOS_MS]
        agg = [p for p in points if (p.model, p.workload) == key and p.mode == "aggregated"]
        if agg:
            base = min(agg, key=lambda p: p.rate)
            ttft0 = statistics.median(t for t in base.ttft if math.isfinite(t))
            if base.median_gap:
                slos += [{"grid": "scaled", "ttft_s": a * ttft0, "gap_s": b * base.median_gap,
                          "ttft_x": a, "gap_x": b} for a in SLO_SCALES for b in SLO_SCALES]
        grids[key] = slos
    return grids


def attainment(p: Point, ttft_s: float, gap_s: float) -> dict[str, float]:
    """Share of requests with TTFT <= ttft_s alone, and together with each token criterion."""
    n = len(p.ttft)
    fast = [t <= ttft_s for t in p.ttft]
    out = {"ttft": sum(fast) / n}
    for c in CRITERIA:
        out[c] = sum(f and v <= gap_s for f, v in zip(fast, getattr(p, c), strict=True)) / n
    return out


def max_rate(rates: list[float], attained: list[float],
             target: float = TARGET) -> tuple[float, str, bool]:
    """Highest offered rate with attainment >= target, interpolated at the first crossing.

    ``rates`` ascending. Status "bracketed": measured rates on both sides of the crossing;
    "above": every rate meets the target (the maximum is at least the returned highest rate);
    "below": even the lowest misses it (the maximum is under the returned lowest rate). The
    flag is False if a rate above the first miss meets the target again.
    """
    miss = next((i for i, a in enumerate(attained) if a < target), None)
    if miss is None:
        return rates[-1], "above", True
    monotonic = all(a < target for a in attained[miss:])
    if miss == 0:
        return rates[0], "below", monotonic
    r0, r1 = rates[miss - 1], rates[miss]
    a0, a1 = attained[miss - 1], attained[miss]
    return r0 + (a0 - target) / (a0 - a1) * (r1 - r0), "bracketed", monotonic


def rate_bounds(rate: float, status: str) -> tuple[float, float]:
    """Interval holding the true maximum rate, from the measured rates only. A rate=inf probe
    does not cap it: a 64-request burst's throughput is not a sustained capacity."""
    if status == "bracketed":
        return rate, rate
    if status == "below":
        return 0.0, rate
    return rate, math.inf


def winner(bounds: dict[str, tuple[float, float]]) -> str:
    """The configuration whose maximum rate is certainly the highest; "none" if none meets the
    target even at its lowest rate, "undetermined" if the intervals overlap."""
    if len(bounds) < 2:
        return "n/a"
    for name, (lo, _) in bounds.items():
        if all(lo > hi for other, (_, hi) in bounds.items() if other != name):
            return name
    return "none" if all(lo == 0 for lo, _ in bounds.values()) else "undetermined"


def _g(x: float | None) -> float | None:
    return None if x is None else float(f"{x:.4g}")


def rate_label(rate: float, status: str) -> str:
    return {"bracketed": "", "above": ">=", "below": "<"}[status] + f"{rate:.3g}"


def score(points: list[Point]) -> tuple[list[dict], list[dict]]:
    """goodput.csv rows (point x SLO) and max_rate.csv rows (configuration x workload x SLO)."""
    groups: dict[tuple[str, str, str], list[Point]] = defaultdict(list)
    for p in points:
        groups[(p.model, p.workload, p.config)].append(p)
    point_rows, rate_rows = [], []
    for (model, workload), slos in slo_grids(points).items():
        configs = sorted(c for m, w, c in groups if (m, w) == (model, workload))
        for slo in slos:
            cols = {"grid": slo["grid"], "ttft_slo_ms": _g(1000 * slo["ttft_s"]),
                    "gap_slo_ms": _g(1000 * slo["gap_s"]), "ttft_x": slo["ttft_x"],
                    "gap_x": slo["gap_x"]}
            bounds: dict[str, dict[str, tuple[float, float]]] = defaultdict(dict)
            group_rows = []
            for config in configs:
                pts = sorted(groups[(model, workload, config)], key=lambda p: p.rate)
                att = [attainment(p, slo["ttft_s"], slo["gap_s"]) for p in pts]
                for p, a in zip(pts, att, strict=True):
                    point_rows.append({
                        "model": model, "config": config, "mode": p.mode, "workload": workload,
                        "request_rate": p.rate, "requests": len(p.ttft),
                        "failed": sum(math.isinf(t) for t in p.ttft),
                        "duration_s": _g(p.duration), **cols,
                        "attainment_ttft": _g(a["ttft"]),
                        **{f"attainment_{c}": _g(a[c]) for c in CRITERIA},
                        **{f"goodput_{c}": _g(a[c] * len(p.ttft) / p.duration)
                           for c in CRITERIA}})
                row = {"model": model, "config": config, "mode": pts[0].mode,
                       "workload": workload, **cols,
                       "rates": " ".join(fmt_rate(p.rate) for p in pts)}
                for c in CRITERIA:
                    rate, status, monotonic = max_rate([p.rate for p in pts], [a[c] for a in att])
                    row |= {f"max_rate_{c}": _g(rate), f"status_{c}": status,
                            f"monotonic_{c}": monotonic}
                    bounds[c][config] = rate_bounds(rate, status)
                group_rows.append(row)
            for c in CRITERIA:
                best = winner(bounds[c])
                for row in group_rows:
                    row[f"winner_{c}"] = best
            rate_rows += group_rows
    return point_rows, rate_rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def print_goodput(rate_rows: list[dict[str, Any]]) -> None:
    """Per model, workload, grid and criterion: how many SLOs each configuration wins, and
    every SLO that a disaggregated configuration wins."""
    cells: dict[tuple, list[dict[str, Any]]] = defaultdict(list)
    for r in rate_rows:
        cells[(r["model"], r["workload"], r["grid"], r["ttft_slo_ms"], r["gap_slo_ms"])].append(r)
    for model in dict.fromkeys(r["model"] for r in rate_rows):
        print(f"\n## {model}: highest rate with >= {TARGET:.0%} of requests meeting the SLO")
        keys = [k for k in cells if k[0] == model]
        for workload, grid, c in dict.fromkeys((k[1], k[2], c) for k in keys for c in CRITERIA):
            group = [cells[k] for k in keys if k[1:3] == (workload, grid)]
            wins = Counter(rows[0][f"winner_{c}"] for rows in group)
            print(f"{workload:14} {grid:8} {c:9}  " + ", ".join(
                f"{w} {n}" for w, n in wins.most_common()) + f"  (of {len(group)} SLOs)")
            for rows in group:
                best = rows[0][f"winner_{c}"]
                if any(r["config"] == best and r["mode"] == "disaggregated" for r in rows):
                    print(f"    {best} wins at TTFT <= {rows[0]['ttft_slo_ms']:g} ms, "
                          f"{c} <= {rows[0]['gap_slo_ms']:g} ms: " + ", ".join(
                              f"{r['config']} {rate_label(r[f'max_rate_{c}'], r[f'status_{c}'])}"
                              for r in rows))


def cmd_goodput(args: argparse.Namespace) -> int:
    points, probes = find_points(args.dirs)
    if not points:
        raise SystemExit(f"no sweep points (bench.json with a finite rate) under {args.dirs}")
    point_rows, rate_rows = score(points)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "goodput.csv", point_rows)
    write_csv(out / "max_rate.csv", rate_rows)
    print(f"scored {len(points)} points (skipped {probes} rate=inf capacity probes)")
    print_goodput(rate_rows)
    print(f"\nwrote {out / 'goodput.csv'} ({len(point_rows)} rows) and "
          f"{out / 'max_rate.csv'} ({len(rate_rows)} rows)")
    return 0


# Fixed per configuration so a configuration keeps its colour in every plot and phase.
CONFIG_COLORS = {"agg": "#4c72b0", "agg_dp4": "#4c72b0", "pd_cuda": "#dd8452",
                 "pd_T0": "#dd8452", "pd_1p3d": "#dd8452", "pd_cpu": "#55a868"}
EXTRA_COLORS = ["#c44e52", "#8172b3", "#937860", "#da8bc3"]
CONFIG_LABELS = {
    "agg": "agg: aggregated (no KV transfer)",
    "pd_cuda": "pd_cuda: P/D, KV via GPU memory",
    "pd_T0": "pd_T0: P/D, KV via GPU memory (TCP, T0)",
    "pd_cpu": "pd_cpu: P/D, KV via host memory",
    "agg_dp4": "agg_dp4: aggregated, 4 data-parallel engines",
    "pd_1p3d": "pd_1p3d: 1 prefill + 3 decode, KV via GPU memory (TCP)",
}
VERDICT_COLORS = {"undetermined": "#d9d9d9", "none": "#ffffff", "n/a": "#ffffff"}
VERDICT_LABELS = {"undetermined": "undetermined (rate ranges overlap)",
                  "none": "none (no configuration meets it at its lowest rate)"}
CRITERION_LABELS = {"tpot": "TPOT", "worst_gap": "worst gap"}
CURVE_STYLES = [("-", "o"), ("--", "s"), (":", "^"), ("-.", "D")]
DEFAULT_CURVE_SLOS = [(0.5, 25.0), (1.0, 50.0), (5.0, 200.0)]


def config_colors(configs: list[str]) -> dict[str, str]:
    extra = iter(EXTRA_COLORS * len(configs))
    return {c: CONFIG_COLORS.get(c) or next(extra) for c in configs}


def _slo(text: str) -> tuple[float, float]:
    ttft_s, gap_ms = (float(x) for x in text.split(","))
    return ttft_s, gap_ms


def cmd_goodput_plot(args: argparse.Namespace) -> int:
    import matplotlib  # only in the plotting environment (e.g. vLLM's CPU image)

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import to_rgb
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter, PercentFormatter

    src = Path(args.dir)
    out = Path(args.out or src)
    out.mkdir(parents=True, exist_ok=True)
    with (src / "max_rate.csv").open() as f:
        rates = list(csv.DictReader(f))
    with (src / "goodput.csv").open() as f:
        points = list(csv.DictReader(f))
    configs = list(dict.fromkeys(r["config"] for r in rates))
    color = config_colors(configs) | VERDICT_COLORS
    legend = [Patch(facecolor=color[k], edgecolor="grey", label=CONFIG_LABELS.get(k, k))
              for k in configs]
    legend += [Patch(facecolor=color[k], edgecolor="grey", label=VERDICT_LABELS[k])
               for k in ("undetermined", "none")]
    cell_note = ("Colour: the configuration whose highest rate is certainly the largest.\n"
                 "Cell text: each configuration's highest rate in req/s;  "
                 "\u2265x = meets the SLO even at its highest measured rate x;  "
                 "<x = misses it already at its lowest measured rate x.")
    written = []

    for model in dict.fromkeys(r["model"] for r in rates):
        short = model.split("/")[-1]
        for grid, xkey, ykey in (("absolute", "ttft_slo_ms", "gap_slo_ms"),
                                 ("scaled", "ttft_x", "gap_x")):
            sel = [r for r in rates if r["model"] == model and r["grid"] == grid]
            if not sel:
                continue
            workloads = list(dict.fromkeys(r["workload"] for r in sel))
            fig, axes = plt.subplots(len(CRITERIA), len(workloads), squeeze=False,
                                     figsize=(5.6 * len(workloads), 4.6 * len(CRITERIA) + 1.2),
                                     layout="constrained")
            for j, workload in enumerate(workloads):
                cells = [r for r in sel if r["workload"] == workload]
                xs = sorted({float(r[xkey]) for r in cells})
                ys = sorted({float(r[ykey]) for r in cells})
                if grid == "absolute":
                    xlabel, ylabel = "TTFT SLO (ms)", "{} SLO (ms)"
                else:
                    r0 = cells[0]
                    base_t = float(r0["ttft_slo_ms"]) / float(r0["ttft_x"])
                    base_g = float(r0["gap_slo_ms"]) / float(r0["gap_x"])
                    xlabel = f"TTFT SLO (\u00d7 unloaded TTFT of {base_t:.0f} ms)"
                    ylabel = "{} SLO" + f" (\u00d7 unloaded ITL of {base_g:.1f} ms)"
                for i, c in enumerate(CRITERIA):
                    ax = axes[i][j]
                    image = [[to_rgb("white")] * len(xs) for _ in ys]
                    text: dict[tuple[int, int], list[str]] = defaultdict(list)
                    for r in cells:
                        x, y = xs.index(float(r[xkey])), ys.index(float(r[ykey]))
                        image[y][x] = to_rgb(color[r[f"winner_{c}"]])
                        label = rate_label(float(r[f"max_rate_{c}"]), r[f"status_{c}"])
                        label = label.replace(">=", "\u2265")
                        text[(x, y)].append(f"{r['config']} {label}")
                    ax.imshow(image, origin="lower", aspect="auto")
                    for (x, y), lines in text.items():
                        ax.text(x, y, "\n".join(lines), ha="center", va="center", fontsize=6.5)
                    ax.set_xticks(range(len(xs)), [f"{v:g}" for v in xs])
                    ax.set_yticks(range(len(ys)), [f"{v:g}" for v in ys])
                    ax.set(xlabel=xlabel, ylabel=ylabel.format(CRITERION_LABELS[c]),
                           title=f"{workload}: TTFT + {CRITERION_LABELS[c]}")
            fig.legend(handles=legend, loc="outside lower center", ncol=3, fontsize=8.5,
                       title=cell_note, title_fontsize=8.5)
            scope = ("absolute SLOs" if grid == "absolute"
                     else "SLOs as multiples of the aggregated engine's unloaded latency")
            fig.suptitle(f"{short}, {scope}: highest request rate (req/s) at which "
                         f"\u2265 {TARGET:.0%} of requests meet both limits")
            path = out / f"slo_map_{short}_{grid}.png"
            fig.savefig(path, dpi=110)
            plt.close(fig)
            written.append(path)

        sel = [p for p in points if p["model"] == model and p["grid"] == "absolute"]
        workloads = list(dict.fromkeys(p["workload"] for p in sel))
        slos = list(zip(args.curve_slo or DEFAULT_CURVE_SLOS, CURVE_STYLES, strict=False))
        sel_configs = list(dict.fromkeys(p["config"] for p in sel))
        fig, axes = plt.subplots(len(workloads), len(CRITERIA), squeeze=False,
                                 figsize=(6.4 * len(CRITERIA), 3.4 * len(workloads) + 2.2),
                                 layout="constrained")
        for i, workload in enumerate(workloads):
            for j, c in enumerate(CRITERIA):
                ax = axes[i][j]
                for config in sel_configs:
                    for (ttft_s, gap_ms), (ls, marker) in slos:
                        curve = sorted(
                            (float(p["request_rate"]), float(p[f"attainment_{c}"])) for p in sel
                            if p["workload"] == workload and p["config"] == config
                            and math.isclose(float(p["ttft_slo_ms"]), 1000 * ttft_s)
                            and math.isclose(float(p["gap_slo_ms"]), gap_ms))
                        if curve:
                            ax.plot(*zip(*curve, strict=True), linestyle=ls, marker=marker,
                                    ms=4.5, lw=1.4, color=color[config], alpha=0.9)
                ax.axhline(TARGET, color="black", lw=0.8, ls=(0, (1, 2)))
                ax.set_xscale("log")
                ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                ax.xaxis.set_minor_formatter(NullFormatter())
                ax.yaxis.set_major_formatter(PercentFormatter(1.0))
                ax.set(xlabel="offered request rate (req/s, log scale)",
                       ylabel="requests meeting the SLO", ylim=(-0.03, 1.03),
                       title=f"{workload}: TTFT + {CRITERION_LABELS[c]}")
                ax.grid(alpha=0.3)
        def header(text: str) -> Line2D:
            return Line2D([], [], color="none", label=text)

        columns = [[header("Colour: configuration"),
                    *(Line2D([], [], color=color[k], lw=3, label=CONFIG_LABELS.get(k, k))
                      for k in sel_configs),
                    Line2D([], [], color="black", lw=0.8, ls=(0, (1, 2)),
                           label=f"{TARGET:.0%} attainment target")]]
        columns += [[header(f"Line style and marker: SLO ({CRITERION_LABELS[c]} column)"),
                     *(Line2D([], [], color="dimgrey", linestyle=ls, marker=marker, ms=5,
                              lw=1.4, label=f"TTFT \u2264 {ttft_s:g} s and "
                                            f"{CRITERION_LABELS[c]} \u2264 {gap_ms:g} ms")
                       for (ttft_s, gap_ms), (ls, marker) in slos)] for c in CRITERIA]
        rows = max(len(col) for col in columns)
        handles = [h for col in columns for h in col + [header("")] * (rows - len(col))]
        fig.legend(handles=handles, loc="outside lower center", ncol=len(columns), fontsize=9)
        fig.suptitle(f"{short}: share of requests meeting each SLO vs offered request rate")
        path = out / f"attainment_{short}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        written.append(path)
    for path in written:
        print(f"wrote {path}")
    return 0


SWEEP_METRICS = {"p99_ttft_ms": "TTFT p99 in ms (log scale)",
                 "p99_itl_ms": "ITL p99 in ms (log scale)",
                 "median_e2el_ms": "end-to-end latency p50 in ms (log scale)"}
SWEEP_X = "offered request rate (req/s)"


def stage_sweeps(model_dir: Path, stage: Path) -> dict[str, str]:
    """Copy every <config>/sweep/<workload>/rate=<r>/summary.json under ``model_dir`` into
    ``stage`` for `vllm bench sweep plot`, adding a configuration label and the plotted
    metrics under readable column names (which become its axis labels). Values are unchanged.
    Returns the colour of each configuration label."""
    labels = {}
    for f in sorted(model_dir.glob("*/sweep/*/rate=*/summary.json")):
        if f.parent.name == "rate=inf":
            continue
        config = f.parents[3].name
        labels[config] = CONFIG_LABELS.get(config, config)
        rows = json.loads(f.read_text())
        for r in rows:
            r |= {"configuration": labels[config], "model_name": r["model_id"].split("/")[-1],
                  SWEEP_X: r["request_rate"]}
            r |= {name: r[key] for key, name in SWEEP_METRICS.items()}
        dest = stage / config / f.parents[1].name / f.parent.name / "summary.json"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(rows))
    colors = config_colors(list(labels))
    return {label: colors[config] for config, label in labels.items()}


def cmd_sweep_plot(args: argparse.Namespace) -> int:
    import tempfile

    if not shutil.which("vllm"):
        raise SystemExit("needs vLLM: VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh "
                         "-m pdcluster.bench sweep-plot ...")
    out = Path(args.out).resolve()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        colors = stage_sweeps(Path(args.model_dir), stage / "data")
        if not colors:
            raise SystemExit(f"no <config>/sweep/*/rate=*/summary.json under {args.model_dir}")
        # seaborn takes the curve colours from matplotlib's cycle, in sorted label order
        cycle = ", ".join(f"'{colors[k].lstrip('#')}'" for k in sorted(colors))
        (stage / "matplotlibrc").write_text(f"axes.prop_cycle: cycler('color', [{cycle}])\n")
        for key, name in SWEEP_METRICS.items():
            subprocess.run(
                ["vllm", "bench", "sweep", "plot", str(stage / "data"), "--fig-dir", str(out),
                 "--fig-name", key, "--var-x", SWEEP_X, "--var-y", name,
                 "--curve-by", "configuration,configuration", "--col-by", "model_name,workload",
                 "--scale-y", "log", "--no-error-bars", "--fig-height", "4", "--fig-dpi", "120"],
                check=True, env={**os.environ, "MATPLOTLIBRC": str(stage / "matplotlibrc")})
            print(f"wrote {out / key}.png")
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
    p.add_argument("probe", help="sweep directory of the probe run, or an earlier plan.json "
                   "(reuses the capacities it recorded)")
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

    p = sub.add_parser("repeats", help="variance of points measured more than once")
    p.add_argument("dirs", nargs="+", help="sweep directories (e.g. sweep, repeat_1..3)")
    p.add_argument("--out", help="CSV file")
    p.set_defaults(func=cmd_repeats)

    p = sub.add_parser("balance", help="requests, preemptions and KV usage per decoding engine")
    p.add_argument("dirs", nargs="+", help="directories searched for engine_metrics.json")
    p.add_argument("--out", help="CSV file, one row per point and engine")
    p.set_defaults(func=cmd_balance)

    p = sub.add_parser("goodput", help="score sweeps against TTFT and inter-token SLOs")
    p.add_argument("dirs", nargs="+",
                   help="directories searched for <config>/<sweep>/<workload>/rate=<r>/bench.json")
    p.add_argument("--out", required=True, help="directory for goodput.csv and max_rate.csv")
    p.set_defaults(func=cmd_goodput)

    p = sub.add_parser("goodput-plot", help="SLO maps and attainment curves (needs matplotlib)")
    p.add_argument("dir", help="directory with goodput.csv and max_rate.csv")
    p.add_argument("--out", help="directory for the PNGs (default: the input directory)")
    p.add_argument("--curve-slo", type=_slo, action="append",
                   help="TTFT seconds,gap ms from the absolute grid, repeatable "
                        "(default: 0.5,25 1,50 5,200)")
    p.set_defaults(func=cmd_goodput_plot)

    p = sub.add_parser("sweep-plot", help="latency vs request rate per workload and "
                       "configuration, via `vllm bench sweep plot` (needs vLLM)")
    p.add_argument("model_dir", help="directory with <config>/sweep/<workload>/rate=<r>/")
    p.add_argument("--out", required=True, help="directory for the PNGs")
    p.set_defaults(func=cmd_sweep_plot)

    p = sub.add_parser("fetch", help="download and verify the workloads' datasets")
    p.add_argument("--workloads", default=str(DEFAULT_WORKLOADS))
    p.set_defaults(func=cmd_fetch)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
