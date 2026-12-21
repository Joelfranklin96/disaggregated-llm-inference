# Benchmark harness

How the project measures a deployment. The harness was built in Phase 2 and verified against
mock engines, then used with real vLLM in the Phase 3, 5 and 6 GPU sessions.

## What runs

```mermaid
flowchart LR
    Bench["vllm bench serve"] -->|"streaming /v1/completions"| Target
    subgraph Target["topology target"]
        Router["router (vLLM toy proxy)"] --> P["prefill"]
        Router --> D["decode"]
    end
    Runner["pdcluster-bench"] -->|"runs per point"| Bench
    Runner -->|"/metrics before + after, gauges every 1 s"| P
    Runner --> D
    Runner -->|"POST /reset_prefix_cache"| P
    Runner --> D
```

- **Load generator: `vllm bench serve`**, vLLM's own client. It sends streaming requests
  with Poisson arrivals at a fixed request rate and measures time to first token (TTFT), time
  per output token (TPOT), inter-token latency (ITL), end-to-end latency (E2EL) and
  throughput on the client side. GPU hosts use the `vllm` in the pinned image. Locally,
  `scripts/vllm_cpu.sh` runs it from vLLM's CPU image of the same release.
- **Target:** vLLM's unmodified round-robin reference proxy
  (`third_party/vllm/toy_proxy_server.py`) for disaggregated runs, or the vLLM server with
  its internal data-parallel balancer for aggregated runs. Phase 4 scored existing sweeps;
  it did not introduce a custom router.
- **`pdcluster-bench run`** sweeps workloads × request rates. It does not measure latency
  itself; it records what the engines saw during each benchmark point.

## One benchmark point

For each (workload, request rate):

1. Reset every engine's prefix cache. Every rate reuses the same prompts (same seed), so
   without the reset later points would skip prefill. vLLM serves this endpoint only with
   `VLLM_SERVER_DEV_MODE=1`, which the GPU topologies set.
2. Snapshot every engine's `/metrics` and start sampling its gauges (running and waiting
   requests, KV-cache usage) once per second.
3. Run `vllm bench serve` with `--save-result --save-detailed`.
4. Snapshot again. Counters and histograms are cumulative, so `after - before` is this
   point's share.

Before a workload's first point, a short unmeasured warmup (8 requests, different seed) runs.
Points that already have a `summary.json` are skipped, so a sweep interrupted on a GPU pod can
be rerun with the same command.

## Files per point

`<out>/<workload>/rate=<r>/`:

| File | Contents |
| --- | --- |
| `bench.json` | `vllm bench serve` result, including per-request TTFTs, ITLs, lengths and generated texts. |
| `engine_metrics.json` | Per engine: counter and histogram deltas (with p50/p90/p99 interpolated from buckets), gauge time series, KV-transfer summary. |
| `raw_metrics/*.prom` | The raw before/after `/metrics` text, for re-analysis. |
| `summary.json` | One flat record: `bench.json` scalars, the point's parameters (topology, mode, workload, rate, revision) and server-side headline numbers (`kv_*`, `<role>_max_waiting`, `<role>_max_kv_usage`). |
| `bench.log` | Console output of the run. |

`<out>/summary.csv` has one row per point and `<out>/sweep.json` records the invocation.
`summary.json` uses the layout that vLLM's plotting tool reads, so any sweep directory (or a
parent of several) can be plotted directly:

```bash
scripts/vllm_cpu.sh bench sweep plot runs/bench/SWEEP \
    --var-x request_throughput --var-y p99_ttft_ms --curve-by mode --col-by workload
```

For a session's `<model>/<config>/sweep` directories, `pdcluster-bench sweep-plot` runs the
same tool for p99 TTFT, p99 ITL and median end-to-end latency. It labels each configuration
and gives it the fixed colour that the goodput plots use, and it puts units on the axes:

```bash
VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench sweep-plot \
    runs/SESSION/Llama-3.1-8B-Instruct --out results/phaseN/Llama-3.1-8B-Instruct
```

## Which numbers come from where

- **Client side (`vllm bench serve`):** TTFT, TPOT, ITL, E2EL percentiles and throughput.
  These are the reported latencies, measured as a user sees them, through the router.
- **Server side (engine `/metrics`):**
  - KV transfers, from the decode engine's NIXL metrics (`vllm:nixl_xfer_time_seconds`,
    `vllm:nixl_bytes_transferred`): count, bytes, total and mean time, effective MB/s,
    failures and expiries.
  - Queue depth and KV-cache usage over time, per role.
  - Per-engine latency histograms (each engine's own TTFT, queue, prefill and decode time).
    These split a disaggregated request into its prefill and decode parts. Their quantiles
    are only as precise as vLLM's histogram buckets; means are exact.

## Workloads

`configs/workloads.yaml`:

| Workload | Prompts | Output | Stresses |
| --- | --- | --- | --- |
| `sharegpt` | ShareGPT V3 conversations (pinned revision, checksum-verified, downloaded on first use) | as in the data, ends at EOS | realistic mix |
| `prefill_heavy` | random, 4,096 tokens | 64 tokens (`--ignore-eos`) | prefill; largest KV transfers |
| `decode_heavy` | random, 256 tokens | 1,024 tokens (`--ignore-eos`) | decode; small KV transfers |

All use greedy sampling and seed 0. The request rates in the file are starting points. GPU
sessions derive rates from a capacity probe instead:

```bash
pdcluster-bench run TOPO --out runs/x/probe --rates inf --num-prompts 64   # saturation
pdcluster-bench plan runs/x/probe --out runs/x/plan.json                   # 25-100% of it
pdcluster-bench run TOPO --out runs/x/sweep --plan runs/x/plan.json
```

Each planned point gets about 60 s of arrivals (`--seconds`). To compare two topologies at
the same offered load, plan the slower one from the faster one's probe with
`--limit SLOWER_PROBE`: rates far above the slower topology's capacity are replaced by its
capacity, so no point runs for many minutes.

`plan` and `--limit` also accept a recorded `plan.json` instead of a probe directory; its
`capacity` entry is used. Phase 5 replans from Phase 3's aggregated plan this way, so a rerun
uses the same rates as the earlier session unless capacity changed.

## Repeated points

`bench run` skips points that already have results, so a repeat of a point goes into its own
`--out` directory. `pdcluster-bench repeats DIRS... --out repeats.csv` groups the points of
all `DIRS` by model, topology, workload and rate, and for every group measured at least twice
reports the mean, standard deviation and coefficient of variation of request throughput,
median and p99 TTFT, p99 inter-token latency and the share of requests with a gap above
100 ms. The coefficient of variation is the smallest difference between configurations that a
result may call real. Give `goodput` only the sweep directories, not the repeats.

## Balance across engines

`pdcluster-bench balance DIRS... --out balance.csv` reads the `engine_metrics.json` of every
point under `DIRS` and reports, for each decoding unit, the requests it completed, its
preemptions, and the mean and peak of its running and waiting requests and KV cache usage.
A decoding unit is a decode instance of a P/D topology, or one data-parallel engine of an
aggregated server (vLLM labels each engine's metrics separately). Prefill instances are
skipped. A wide spread of requests or KV usage between units shows that the router or the
data-parallel scheduler, not the topology, limited a point.

## Goodput under latency SLOs

`pdcluster-bench goodput DIRS... --out OUT` scores finished sweeps offline. It reads every
`<config>/<sweep>/<workload>/rate=<r>/bench.json` below `DIRS`; the `<config>` directory names
the configuration, and rate=inf probes are skipped. A request meets an SLO (TTFT ≤ T, token
timing ≤ G) under two token criteria: TPOT, computed as in `vllm bench serve --goodput`, and
the worst inter-token gap of the request, which captures stalls. It writes:

- `goodput.csv`: per point and SLO, attainment (share of requests meeting it) and goodput
  (meeting requests per second);
- `max_rate.csv`: per configuration, workload and SLO, the highest offered rate with ≥ 90%
  attainment, interpolated between measured rates or reported as a bound when not bracketed,
  and which configuration certainly sustains the highest rate.

SLOs are an absolute grid and multiples of the lowest-rate aggregated point's median TTFT and
gap. `goodput-plot OUT` draws SLO maps and attainment curves (matplotlib, so through
`VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench goodput-plot OUT`).
Method details and the Phase 3 results: [phase4_goodput.md](phase4_goodput.md).

## Local use (mock engines)

```bash
pdcluster-launch up configs/topologies/mock_1p1d.yaml --run-dir runs/mock_pd
pdcluster-launch wait configs/topologies/mock_1p1d.yaml --timeout 30
pdcluster-bench run configs/topologies/mock_1p1d.yaml --out runs/bench/mock_pd \
    -w prefill_heavy -w decode_heavy --rates 4,inf --num-prompts 40
pdcluster-launch down --run-dir runs/mock_pd
```

The mock engine makes every measurement path produce data: vLLM-named latency histograms,
NIXL transfer metrics with vLLM's block-granular byte accounting, and the streamed `usage`
that `vllm bench serve` reads. Its latencies are linear knobs, and it counts prompt tokens as
words, so **mock numbers say nothing about vLLM performance.**

## Live dashboards

`scripts/dashboards.sh up TOPOLOGY` starts Prometheus and Grafana in Docker. It uses vLLM's
own dashboard, fetched at the pinned release, and a Prometheus config generated from the
topology (`pdcluster-metrics prometheus-config`). Grafana is at <http://localhost:3000>, with
no login. For engines on a GPU pod, forward their ports over SSH first. The dashboards are for
watching a run; the per-point files above are the record.

## On a GPU host (Phase 3 onwards)

The harness runs inside the pinned vLLM container next to the engines:

```bash
python3 -m pdcluster.launcher up configs/topologies/2gpu_1p1d.yaml --run-dir runs/pd
python3 -m pdcluster.launcher wait configs/topologies/2gpu_1p1d.yaml --timeout 900
python3 -m pdcluster.bench run configs/topologies/2gpu_1p1d.yaml --out runs/bench/pd_1b
```

The aggregated baseline on the same GPUs is `configs/topologies/2gpu_agg_dp2.yaml`: one vLLM
server with two data-parallel engines. `scripts/phase3_session.sh` runs probes, plans and
sweeps for both, plus the KV probe; see [phase3_runbook.md](phase3_runbook.md).
`scripts/phase5_session.sh` adds transport variants, repeats and equivalence controls; see
[phase5_runbook.md](phase5_runbook.md). `scripts/phase6_session.sh` compares
`4gpu_agg_dp4.yaml` with `4gpu_1p3d.yaml` on four GPUs; see
[phase6_runbook.md](phase6_runbook.md).
