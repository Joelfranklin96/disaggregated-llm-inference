import json
import math
import sys
from pathlib import Path

import pytest

from pdcluster import bench
from pdcluster.topology import load_topology

ROOT = Path(__file__).resolve().parents[1]

# Stand-in for `vllm bench serve`: streams --num-prompts completions through --base-url and
# saves a result file with the keys the runner reads. The real tool runs in Docker (see README).
FAKE_BENCH = '''
import argparse, json, os, time
import httpx
p = argparse.ArgumentParser()
for a in ("--base-url", "--model", "--result-dir", "--result-filename", "--request-rate"):
    p.add_argument(a)
p.add_argument("--num-prompts", type=int)
args, _ = p.parse_known_args()
with open(os.environ["FAKE_BENCH_CALLS"], "a") as f:
    f.write(json.dumps({"rate": args.request_rate, "n": args.num_prompts,
                        "saved": bool(args.result_dir)}) + "\\n")
ttfts = []
with httpx.Client(timeout=10) as c:
    for i in range(args.num_prompts):
        body = {"model": args.model, "prompt": " ".join(["tok"] * (100 + i)), "max_tokens": 4,
                "stream": True, "stream_options": {"include_usage": True}}
        t0 = time.perf_counter()
        with c.stream("POST", args.base_url + "/v1/completions", json=body) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if len(ttfts) <= i and line.startswith("data: {"):
                    ttfts.append(time.perf_counter() - t0)
if args.result_dir:
    result = {"completed": args.num_prompts, "failed": 0, "request_throughput": 1.0,
              "median_ttft_ms": 1000 * sorted(ttfts)[len(ttfts) // 2], "ttfts": ttfts}
    with open(os.path.join(args.result_dir, args.result_filename), "w") as f:
        json.dump(result, f)
'''


def test_workloads_file():
    common, workloads = bench.load_workloads(bench.DEFAULT_WORKLOADS)
    assert common[:2] == ["--seed", "0"]
    assert set(workloads) == {"sharegpt", "prefill_heavy", "decode_heavy"}
    assert workloads["sharegpt"].dataset["sha256"]
    assert "--ignore-eos" in workloads["decode_heavy"].args


def test_bench_argv_order_and_metadata():
    topo = load_topology(ROOT / "configs/topologies/mock_1p1d.yaml")
    common, workloads = bench.load_workloads(bench.DEFAULT_WORKLOADS)
    argv = bench.bench_argv(["vllm", "bench", "serve"], topo, "http://127.0.0.1:8000",
                            workloads["sharegpt"], common, math.inf, 50,
                            result_dir=Path("/r"), data=Path("/d/s.json"),
                            extra=["--seed", "1"], meta={"workload": "sharegpt"})
    assert argv[:5] == ["vllm", "bench", "serve", "--base-url", "http://127.0.0.1:8000"]
    assert argv[argv.index("--tokenizer") + 1] == "unsloth/Llama-3.2-1B-Instruct"
    assert argv[argv.index("--dataset-path") + 1] == "/d/s.json"
    assert argv[argv.index("--request-rate") + 1] == "inf"
    # later flags win in argparse: the extra --seed overrides common_args
    assert [argv[i + 1] for i, a in enumerate(argv) if a == "--seed"] == ["0", "1"]
    assert argv[argv.index("--metadata") + 1] == "workload=sharegpt"


def test_sweep_end_to_end(mock_pd, tmp_path, monkeypatch, capsys):
    fake = tmp_path / "fake_bench.py"
    fake.write_text(FAKE_BENCH)
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_BENCH_CALLS", str(calls))
    workloads = tmp_path / "workloads.yaml"
    workloads.write_text(
        "common_args: [--seed, '0']\n"
        "workloads:\n"
        "  tiny: {args: [--dataset-name, random], num_prompts: 6, rates: [2, inf]}\n")
    out = tmp_path / "sweep"
    argv = ["run", str(mock_pd.topology), "--out", str(out), "--workloads", str(workloads),
            "--bench-cmd", f"{sys.executable} {fake}", "--warmup-prompts", "2",
            "--sample-interval", "0.05"]

    assert bench.main(argv) == 0
    runs = [json.loads(line) for line in calls.read_text().splitlines()]
    assert runs == [{"rate": "inf", "n": 2, "saved": False},  # warmup
                    {"rate": "2", "n": 6, "saved": True},
                    {"rate": "inf", "n": 6, "saved": True}]

    record = json.loads((out / "tiny/rate=2/summary.json").read_text())[0]
    assert record["completed"] == 6
    assert record["mode"] == "disaggregated"
    assert record["request_rate"] == 2.0
    assert "ttfts" not in record  # lists stay in bench.json only
    # one KV read per request, each prompt (100-105 tokens) fits 2 blocks of 64 x 128 KiB
    assert record["kv_transfers"] == 6
    assert record["kv_bytes"] == 6 * 2 * 64 * 131072
    assert record["kv_failed"] == 0
    assert record["decode_max_waiting"] == 0

    engines = json.loads((out / "tiny/rate=2/engine_metrics.json").read_text())["engines"]
    assert engines["decode-0"]["kv_transfer"]["transfers"] == 6
    assert engines["prefill-0"]["kv_transfer"] is None or \
        engines["prefill-0"]["kv_transfer"]["transfers"] == 0
    assert engines["prefill-0"]["counters"][
        'vllm:request_success_total{engine="0",finished_reason="length",model_name="mock-llama"}'
    ] == 6
    assert (out / "tiny/rate=2/raw_metrics/decode-0.after.prom").exists()
    assert (out / "summary.csv").read_text().count("\n") == 3  # header + 2 points

    # rerun: every point is done, so nothing is sent
    assert bench.main(argv) == 0
    assert len(calls.read_text().splitlines()) == 3
    assert "skip tiny rate=2" in capsys.readouterr().out


FRACTIONS = [0.25, 0.5, 0.75, 1.0]


def test_plan_points_from_capacity():
    assert bench.plan_points(8.0, FRACTIONS, seconds=60, min_prompts=40, max_prompts=300) == [
        {"rate": 2.0, "num_prompts": 120}, {"rate": 4.0, "num_prompts": 240},
        {"rate": 6.0, "num_prompts": 300}, {"rate": 8.0, "num_prompts": 300}]


def test_plan_points_capped_by_slower_topology():
    # P/D saturates at 5 req/s: agg rates up to 1.25 x 5 stay, plus the saturation point
    pts = bench.plan_points(8.0, FRACTIONS, 60, 40, 600, limit=5.0)
    assert [p["rate"] for p in pts] == [2.0, 4.0, 5.0, 6.0]
    # far slower: none of the agg rates is sustainable, so plan around its own capacity
    pts = bench.plan_points(8.0, FRACTIONS, 60, 40, 600, limit=1.5)
    assert pts == [{"rate": 0.375, "num_prompts": 40}, {"rate": 0.75, "num_prompts": 45},
                   {"rate": 1.5, "num_prompts": 90}]


def _probe(root: Path, workload: str, throughput: float) -> None:
    point = root / workload / "rate=inf"
    point.mkdir(parents=True)
    (point / "summary.json").write_text(json.dumps(
        [{"workload": workload, "request_rate": math.inf, "request_throughput": throughput}]))


def test_plan_cli_and_sweep_from_plan(mock_pd, tmp_path, monkeypatch, capsys):
    _probe(tmp_path / "agg", "tiny", 8.0)
    _probe(tmp_path / "agg", "other", 8.0)
    _probe(tmp_path / "pd", "tiny", 1.5)  # no P/D probe for "other": not planned
    plan = tmp_path / "plan.json"
    assert bench.main(["plan", str(tmp_path / "agg"), "--limit", str(tmp_path / "pd"),
                       "--out", str(plan), "--seconds", "4", "--min-prompts", "2"]) == 0
    planned = json.loads(plan.read_text())
    assert planned["capacity"] == {"tiny": 8.0, "other": 8.0}
    assert planned["workloads"] == {"tiny": [{"rate": 0.375, "num_prompts": 2},
                                             {"rate": 0.75, "num_prompts": 3},
                                             {"rate": 1.5, "num_prompts": 6}]}
    assert "skip other" in capsys.readouterr().out

    fake = tmp_path / "fake_bench.py"
    fake.write_text(FAKE_BENCH)
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_BENCH_CALLS", str(calls))
    workloads = tmp_path / "workloads.yaml"
    workloads.write_text("workloads:\n  tiny: {args: [--dataset-name, random]}\n"
                         "  other: {args: [--dataset-name, random]}\n")
    assert bench.main(["run", str(mock_pd.topology), "--out", str(tmp_path / "sweep"),
                       "--workloads", str(workloads), "--plan", str(plan),
                       "--bench-cmd", f"{sys.executable} {fake}", "--warmup-prompts", "1",
                       "--sample-interval", "0.05"]) == 0
    runs = [json.loads(line) for line in calls.read_text().splitlines()]
    assert runs == [{"rate": "inf", "n": 1, "saved": False},
                    {"rate": "0.375", "n": 2, "saved": True},
                    {"rate": "0.75", "n": 3, "saved": True},
                    {"rate": "1.5", "n": 6, "saved": True}]
    record = json.loads((tmp_path / "sweep/tiny/rate=1.5/summary.json").read_text())[0]
    assert record["num_prompts"] == 6 and record["kv_transfers"] == 6


def test_plan_from_recorded_plan_reproduces_phase3_rates(tmp_path):
    # Phase 5 reuse: the 8B aggregated plan's capacities, limited by the P/D capacities that
    # Phase 3 probed, give exactly the rates Phase 3 swept for P/D.
    p3 = ROOT / "results/phase3/Llama-3.1-8B-Instruct"
    pd_plan = json.loads((p3 / "pd_cuda/plan.json").read_text())
    for workload, cap in pd_plan["limit_capacity"].items():
        _probe(tmp_path / "pd_probe", workload, cap)
    out = tmp_path / "plan.json"
    assert bench.main(["plan", str(p3 / "agg/plan.json"), "--limit", str(tmp_path / "pd_probe"),
                       "--out", str(out)]) == 0
    assert json.loads(out.read_text())["workloads"] == pd_plan["workloads"]

    # a faster P/D (e.g. faster KV transport) keeps more of the aggregated rates
    faster = tmp_path / "fast_probe"
    _probe(faster, "prefill_heavy", 2.0)
    assert bench.main(["plan", str(p3 / "agg/plan.json"), "--limit", str(faster),
                       "--out", str(out)]) == 0
    rates = [p["rate"] for p in json.loads(out.read_text())["workloads"]["prefill_heavy"]]
    assert rates == [0.796, 1.59, 2.0, 2.39]


def _repeat_point(root: Path, rate: float, throughput: float, ttft: float, gaps: list) -> None:
    point = root / "sharegpt" / f"rate={rate:g}"
    point.mkdir(parents=True)
    (point / "summary.json").write_text(json.dumps([{
        "model": "m", "topology": "t", "workload": "sharegpt", "request_rate": rate,
        "request_throughput": throughput, "median_ttft_ms": ttft, "p99_ttft_ms": 2 * ttft,
        "p99_itl_ms": 20.0, "failed": 0}]))
    (point / "bench.json").write_text(json.dumps({"itls": gaps, "errors": [""] * len(gaps)}))


def test_repeat_stats_and_cli(tmp_path, capsys):
    stall, smooth = [0.02, 0.15], [0.02, 0.03]
    for i, (tput, ttft) in enumerate([(2.0, 100.0), (2.2, 110.0), (1.8, 90.0)]):
        gaps = [stall, smooth, smooth, smooth] if i == 0 else [smooth] * 4
        _repeat_point(tmp_path / f"repeat_{i + 1}", 2.21, tput, ttft, gaps)
    _repeat_point(tmp_path / "repeat_1", 0.796, 1.0, 50.0, [smooth])  # measured once: skipped
    rows = bench.repeat_stats([tmp_path / f"repeat_{i}" for i in (1, 2, 3)])
    assert len(rows) == 1
    r = rows[0]
    assert r["runs"] == 3 and r["rate"] == 2.21
    assert r["request_throughput_mean"] == pytest.approx(2.0)
    assert r["request_throughput_cv"] == pytest.approx(0.1)
    assert r["median_ttft_ms_cv"] == pytest.approx(0.1)
    assert r["p99_itl_ms_cv"] == 0
    assert r["stall_share_mean"] == pytest.approx(0.25 / 3)
    out = tmp_path / "out/repeats.csv"
    assert bench.main(["repeats", *(str(tmp_path / f"repeat_{i}") for i in (1, 2, 3)),
                       "--out", str(out)]) == 0
    assert out.exists() and "10.0%" in capsys.readouterr().out
    assert bench.stall_share({"itls": [[0.2], [0.01]], "errors": ["boom", ""]}) == 0


def test_plan_conflicts_with_explicit_rates(tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text('{"workloads": {}}')
    with pytest.raises(SystemExit, match="--plan sets rates"):
        bench.main(["run", str(ROOT / "configs/topologies/mock_1p1d.yaml"), "--out",
                    str(tmp_path / "x"), "--plan", str(plan), "--rates", "1", "--dry-run"])


def test_dry_run_prints_commands(capsys):
    assert bench.main(["run", str(ROOT / "configs/topologies/2gpu_1p1d.yaml"), "--out",
                       "/nonexistent", "-w", "prefill_heavy", "--rates", "1,inf",
                       "--bench-cmd", "vllm bench serve", "--dry-run"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("$ ")]
    assert len(lines) == 3  # warmup + 2 points
    assert "--base-url http://127.0.0.1:8000" in lines[1]
    assert "--random-input-len 4096" in lines[1]


def _gauge(mean, peak):
    return {"mean": mean, "max": peak, "samples": []}


def test_balance_splits_data_parallel_engines_and_skips_prefill(tmp_path, capsys):
    agg = {"agg-0": {"role": "aggregated", "counters": {
        'vllm:request_success_total{engine="0",finished_reason="length",model_name="m"}': 60.0,
        'vllm:request_success_total{engine="1",finished_reason="length",model_name="m"}': 58.0,
        'vllm:request_success_total{engine="1",finished_reason="stop",model_name="m"}': 3.0,
        'vllm:num_preemptions_total{engine="1",model_name="m"}': 2.0},
        "gauges": {'vllm:kv_cache_usage_perc{engine="0",model_name="m"}': _gauge(0.4, 0.8),
                   'vllm:kv_cache_usage_perc{engine="1",model_name="m"}': _gauge(0.5, 0.9),
                   'vllm:num_requests_running{engine="1",model_name="m"}': _gauge(14.0, 29.0)}}}
    units = bench.balance_units(agg)
    assert units["agg-0:0"] == {"requests": 60.0, "preemptions": 0.0, "kv_mean": 0.4, "kv_max": 0.8}
    assert units["agg-0:1"]["requests"] == 61.0 and units["agg-0:1"]["preemptions"] == 2.0
    assert units["agg-0:1"]["running_max"] == 29.0

    def engine(role, requests):
        return {"role": role, "gauges": {}, "counters": {
            'vllm:request_success_total{engine="0",finished_reason="length",model_name="m"}':
                requests}}

    pd = {"prefill-0": engine("prefill", 90.0), "decode-0": engine("decode", 30.0),
          "decode-1": engine("decode", 31.0), "decode-2": engine("decode", 29.0)}
    assert {u: v["requests"] for u, v in bench.balance_units(pd).items()} == {
        "decode-0": 30.0, "decode-1": 31.0, "decode-2": 29.0}

    point_dir = tmp_path / "pd" / "sweep" / "decode_heavy" / "rate=2"
    point_dir.mkdir(parents=True)
    (point_dir / "engine_metrics.json").write_text(json.dumps(
        {"point": {"topology": "t", "workload": "decode_heavy", "request_rate": 2.0},
         "engines": pd}))
    assert bench.main(["balance", str(tmp_path), "--out", str(tmp_path / "b.csv")]) == 0
    out = capsys.readouterr().out
    assert "pd/sweep/decode_heavy rate=2" in out and "29-31" in out
    assert len((tmp_path / "b.csv").read_text().splitlines()) == 4


def test_stage_sweeps_labels_points_and_skips_probes(tmp_path):
    model_dir = tmp_path / "Llama-3.1-8B-Instruct"
    row = {"model_id": "meta-llama/Llama-3.1-8B-Instruct", "request_rate": 1.5,
           "p99_ttft_ms": 120.0, "p99_itl_ms": 9.0, "median_e2el_ms": 900.0}
    for rel in ("agg/sweep/sharegpt/rate=1.5", "pd_new/sweep/sharegpt/rate=1.5",
                "agg/sweep/sharegpt/rate=inf", "agg/repeat_1/sharegpt/rate=1.5",
                "agg/probe/sharegpt/rate=1.5"):
        (model_dir / rel).mkdir(parents=True)
        (model_dir / rel / "summary.json").write_text(json.dumps([row]))
    colors = bench.stage_sweeps(model_dir, tmp_path / "stage")
    assert colors == {bench.CONFIG_LABELS["agg"]: bench.CONFIG_COLORS["agg"],
                      "pd_new": bench.EXTRA_COLORS[0]}
    staged = sorted((tmp_path / "stage").rglob("summary.json"))
    assert len(staged) == 2
    (agg,) = json.loads((tmp_path / "stage/agg/sharegpt/rate=1.5/summary.json").read_text())
    assert agg["configuration"] == bench.CONFIG_LABELS["agg"]
    assert agg["model_name"] == "Llama-3.1-8B-Instruct"
    assert agg[bench.SWEEP_X] == 1.5
    assert {agg[name] for name in bench.SWEEP_METRICS.values()} == {120.0, 9.0, 900.0}
    assert agg["p99_ttft_ms"] == 120.0
