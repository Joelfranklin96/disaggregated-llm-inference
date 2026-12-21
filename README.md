# Prefill/decode disaggregation with vLLM and NIXL

**When is smoother token streaming worth a slower first token?** This project compares
separate prefill and decode workers with aggregated vLLM replicas on the same GPU budget:
2× RTX 4090 for Llama 3.2 1B and Llama 3.1 8B, then 4× RTX 4090 for the 8B model.
Each comparison ran on one host; the verified KV transfer path was UCX TCP.
**Project complete; $14.79 in GPU rental** ([ledger](costs/ledger.csv)).

[Read the technical report](docs/report.md) · [Benchmark methodology](docs/benchmarking.md) ·
[Experimental evidence](docs/report.md#evidence-and-reproduction) ·
[Preview or publish the portfolio site](docs/publishing_pages.md)

![Four-GPU results: DP4 leads burst throughput and median TTFT; 1P3D lowers p99 inter-token latency](results/phase7/four_gpu_tradeoff.png)

*Llama 3.1 8B. Left: completed requests/s in 256-request burst probes. Middle and
right: latency at the same decode-heavy offered load of 3.39 req/s.*

## What we found

- **Aggregation was the stronger default.** On four GPUs, 1 prefill + 3 decode workers
  reached **67%** of DP4's decode-heavy probe throughput and **40%** on ShareGPT. At
  3.39 offered req/s on decode-heavy traffic, the split reduced p99 inter-token latency
  from **38.7 to 25.2 ms**, but median time to first token rose from **77 to 241 ms**.
- **Decode isolation helped when the worst pause mattered.** No split configuration
  won a latency-target cell based on mean time per output token. On four GPUs, it won
  5 of 180 cells, all based on the longest gap per request; DP4 won 77. The rest were
  undetermined or unmet in the tested range.
- **The KV path mattered more than the copy ceiling.** The same UCX TCP path delivered
  **335–689 MB/s** for the 8B model across hosts. Allowing all UCX transports still
  selected TCP on the verified run; the shared-memory variant failed to start. Host
  staging moved KV faster over TCP but introduced long decode stalls.
- **Greedy mismatches also happened without P/D.** Aggregated-only controls diverged
  near ties and matched 32/32 with batch-invariant kernels on both models. This
  supports batch-dependent numerics, not KV corruption, as the explanation.

These are single-host RTX 4090 results, not a verdict on RDMA, NVLink or cross-host P/D.
See the [report](docs/report.md#limits-and-what-a-faster-link-would-change) for what faster
transport might change and which results are estimates.

## Architecture

```mermaid
flowchart LR
    Client --> Proxy["vLLM reference proxy"]
    Proxy -->|"1. Prefill request"| P["vLLM prefill"]
    P -->|"2. KV metadata"| Proxy
    Proxy -->|"3. Decode request + metadata"| D["vLLM decode"]
    D -->|"4. Pull KV via NIXL / UCX TCP"| P
    D -->|"5. Stream tokens"| Proxy
    Proxy -->|"Relay stream"| Client
```

The diagram shows P/D. The proxy uses round-robin and sends metadata, not KV bytes.
In the aggregated baseline, one vLLM server balances requests across data-parallel
replicas that each handle both prefill and decode.

## How it was measured

- **Control the comparison.** Use the [pinned stack](configs/versions.env) (vLLM 0.35.0,
  NIXL 1.5.2) with the same GPU count per comparison. In the four-GPU run, all engines
  had the same pinned KV-cache budget of 27,136 tokens.
- **Separate prompt and generation costs.** Sweep offered request rates on ShareGPT,
  long prompts with short outputs, and short prompts with long outputs. Collect
  client timings with `vllm bench serve`, and sample engine queues, KV use, preemptions
  and NIXL counters with Prometheus.
- **Verify the transport and score latency jointly.** Parse actual UCX READ paths and
  fit isolated transfer time to KV size. Compare both time to first token (TTFT) and
  either mean token time (TPOT) or longest gap at 90% request attainment. Keep results
  with no bracketed crossing as bounds instead of equating burst throughput to
  sustainable capacity.

## Repository guide

| Component | Purpose |
| --- | --- |
| [`configs/`](configs/) | Pinned image, workload definitions, GPU assignments and endpoints. |
| [`src/pdcluster/`](src/pdcluster/) | Launch and mock tools; sweeps, metrics, KV probes, transport verification and goodput scoring. |
| [`third_party/vllm/`](third_party/vllm/) | vLLM's upstream P/D proxy; the project does not replace the proxy, engine or connector. |
| [`scripts/`](scripts/) | Scripted hardware sessions, SSH transfer, dashboards and the pinned CPU wrapper. |
| [`results/`](results/) | Per-phase CSVs, logs and plots; the final comparison figures are reproducible from these files. |
| [`docs/`](docs/) | Technical report, methods, phase write-ups and [approved project plan](docs/project_plan.md). |

## Run locally without a GPU

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) on Linux or WSL2. From the repo root:

```bash
uv venv --python 3.12 ../pdcluster-venv
source ../pdcluster-venv/bin/activate
uv pip sync requirements/dev.txt
python -m pytest -q
ruff check src tests results/phase7
```

GPU dependencies stay in the pinned images. The mock smoke test needs neither Docker
nor model credentials:

```bash
pdcluster-launch up configs/topologies/mock_1p1d.yaml --run-dir runs/mock
pdcluster-launch wait configs/topologies/mock_1p1d.yaml --run-dir runs/mock --timeout 30
pdcluster-smoke --prefill http://127.0.0.1:8100 --decode http://127.0.0.1:8200 \
    --model mock-llama --require-match
pdcluster-launch down --run-dir runs/mock
```

Mock timings validate wiring, not performance. See [the benchmark walkthrough](docs/benchmarking.md)
to run a sweep with Docker, or [rebuild the report plots](docs/report.md#evidence-and-reproduction)
without renting hardware. On WSL2, enable Docker Desktop's integration for the distro first.

## GPU sessions

Paid sessions follow written runbooks and need explicit approval first:

- Phase 1: [docs/phase1_runbook.md](docs/phase1_runbook.md) (results:
  [docs/phase1_results.md](docs/phase1_results.md), evidence in `results/phase1/`)
- Phase 3: [docs/phase3_runbook.md](docs/phase3_runbook.md) (results:
  [docs/phase3_results.md](docs/phase3_results.md), evidence in `results/phase3/`)
- Phase 5: [docs/phase5_runbook.md](docs/phase5_runbook.md) (results:
  [docs/phase5_results.md](docs/phase5_results.md), evidence in `results/phase5/`)
- Phase 6: [docs/phase6_runbook.md](docs/phase6_runbook.md) (results:
  [docs/phase6_results.md](docs/phase6_results.md), evidence in `results/phase6/`)
