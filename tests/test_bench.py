import json
import math
import sys
from pathlib import Path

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


def test_dry_run_prints_commands(capsys):
    assert bench.main(["run", str(ROOT / "configs/topologies/2gpu_1p1d.yaml"), "--out",
                       "/nonexistent", "-w", "prefill_heavy", "--rates", "1,inf",
                       "--bench-cmd", "vllm bench serve", "--dry-run"]) == 0
    lines = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("$ ")]
    assert len(lines) == 3  # warmup + 2 points
    assert "--base-url http://127.0.0.1:8000" in lines[1]
    assert "--random-input-len 4096" in lines[1]
