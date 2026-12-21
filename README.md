# Disaggregated Prefill/Decode LLM Inference on vLLM + NIXL

Prefill (prompt processing, compute-bound) and decode (token generation, memory-bandwidth-bound)
run on separate vLLM instances, possibly on different GPU types. The KV cache produced by
prefill is transferred to the decode instance with NIXL (UCX over TCP). A custom router
schedules requests across prefill and decode pools and is evaluated against round-robin.

Project constraints: $100 total cloud budget, no local NVIDIA GPU. All logic is developed and
tested locally against a mock engine; GPU time is rented only for short, scripted sessions.

**Status:**
- Phase 1 (foundations) complete. Validated on hardware on 2026-12-16 (2x RTX 4090):
  vLLM 1P1D with KV transfer over NIXL/UCX TCP, with decode outputs identical to
  non-disaggregated outputs. See [docs/phase1_results.md](docs/phase1_results.md).
- Phase 2 (benchmark harness) complete locally: `vllm bench serve` sweeps with per-point
  engine and NIXL metrics, and vLLM's Grafana dashboard, verified against the mock engines.
  First GPU use is in Phase 3. See [docs/benchmarking.md](docs/benchmarking.md).
- Phase 3 (disaggregation and KV transfer cost) complete. Measured on hardware on 2026-12-18
  (2x RTX 4090, Llama 3.2 1B and 3.1 8B). With KV forced over UCX TCP (about 400 MB/s),
  1P1D loses to the aggregated baseline on TTFT and throughput, but removes the decode stalls
  that long prefills cause. Greedy outputs match the aggregated reference for 44-50% of
  prompts, which points to compiled-path numerics; a control run is still to come. See
  [docs/phase3_results.md](docs/phase3_results.md).
- Phase 4 (goodput under latency SLOs) complete locally, from the Phase 3 data. 1P1D beats
  aggregated serving only under worst-gap SLOs on the 8B (ShareGPT gaps ≤ 25-50 ms,
  decode-heavy ≤ 25 ms at low load); aggregated wins or ties on every per-token-mean (TPOT)
  SLO. Predictions for Phases 5 and 6 are written down. See
  [docs/phase4_goodput.md](docs/phase4_goodput.md).
- Phase 5 (intra-node transport, equivalence controls, repeatability) complete. Measured on
  hardware on 2026-12-21 (2x RTX 4090). Without GPU peer-to-peer, UCX uses TCP whatever it
  is allowed, so TCP stays the transport. On this pod the same TCP path ran at about
  690 MB/s, 74% faster than in Phase 3, apparently because of the host CPU. At that speed
  P/D's `prefill_heavy` capacity and TTFT improved in proportion, and its goodput wins grew
  from 20 to 37 of 540 SLO cells, all on worst gap. It still wins no TPOT cell and still
  loses raw throughput. Output divergences are batch-dependent numerics: two aggregated
  engines diverge alike, and batch-invariant mode makes them identical. See
  [docs/phase5_results.md](docs/phase5_results.md).

- Phase 6 (1 prefill + 3 decode vs 4 aggregated engines, 8B, 4x RTX 4090) complete.
  Measured on hardware on 2026-12-21, with the same pinned KV cache size on every engine.
  Giving 3 of 4 GPUs to decode does not pay off: 1P3D reached 67% of the aggregated
  capacity on decode-heavy traffic (it decodes on 3 GPUs while the prefill GPU idles) and
  40% on ShareGPT (limited by the TCP link, 335 MB/s on this pod). It won 5 of 180 SLO
  cells, all on worst gap; aggregated won 77. Its TTFT was about 3x higher and its ITL p99
  lower at load. See [docs/phase6_results.md](docs/phase6_results.md).

Remaining work (Phase 7 final report), decisions and budget:
[docs/project_plan.md](docs/project_plan.md).

## How the pieces fit

```mermaid
flowchart LR
    Client --> Router["Router (vLLM's proxy now, custom router in Phase 4)"]
    Router -->|"1. prefill, max_tokens=1"| P["vLLM prefill (kv_producer)"]
    P -->|"kv_transfer_params"| Router
    Router -->|"2. decode + kv_transfer_params"| D["vLLM decode (kv_consumer)"]
    D -->|"3. pull KV blocks via NIXL / UCX TCP"| P
```

| Component | Purpose |
| --- | --- |
| `configs/versions.env` | Pinned GPU stack: vLLM image digest, expected vLLM/NIXL/UCX/CUDA versions, driver floor, models. |
| `configs/topologies/*.yaml` | Declarative description of nodes and engine instances (role, GPUs, ports, NIXL side channel). |
| `src/pdcluster/topology.py` | Validates a topology and turns each instance into its `vllm serve ... --kv-transfer-config` command, and the router into its command. |
| `src/pdcluster/launcher.py` | `render / up / wait / down` for a topology on one node (engines and router); logs and PIDs go to a run directory. `wait` fails as soon as a started process exits; engines run with line-buffered output so C-library logs (UCX) are complete. |
| `third_party/vllm/toy_proxy_server.py` | vLLM's reference P/D proxy (round-robin), vendored unmodified at v0.35.0. The router in front of P/D topologies until Phase 4, and the baseline after. |
| `src/pdcluster/protocol.py` | The P/D request rewrite from vLLM's reference proxy (prefill body, decode body). Shared by the smoke client and the router. |
| `src/pdcluster/mock_engine.py` | CPU-only stand-in for a vLLM OpenAI server: same P/D protocol, simulated KV pull between instances, vLLM-named Prometheus metrics. Lets the launcher, smoke client and router be tested without a GPU. |
| `src/pdcluster/pd_smoke.py` | Sends prompts (built-in or ShareGPT) through prefill -> decode and compares with a non-disaggregated reference; or compares any two servers (or a saved run) prompt by prompt. Optionally records top-2 logprobs, to report the first differing token and how close the two candidates were. |
| `src/pdcluster/kv_probe.py` | `pdcluster-kvprobe`: KV transfer time, prefill time and TTFT per prompt length, one request at a time; fits the transfer cost model and infers the KV block size. |
| `src/pdcluster/transport.py` | `pdcluster-transport`: reads UCX's protocol tables (`UCX_PROTO_INFO=y`) from engine logs to show which transport carried the KV, and checks it against the expected one, the bytes per token and the fitted bandwidth. |
| `configs/workloads.yaml` | Benchmark workloads (ShareGPT, prefill-heavy, decode-heavy) as `vllm bench serve` arguments, with default request rates. |
| `src/pdcluster/bench.py` | `pdcluster-bench`: sweeps workloads x request rates with `vllm bench serve` and records each engine's metrics per point; plans rates from a capacity probe or a recorded plan; scores finished sweeps against TTFT and inter-token SLOs (`goodput`, `goodput-plot`); plots latency vs rate per configuration through `vllm bench sweep plot` (`sweep-plot`); summarises the variance of repeated points (`repeats`); reports requests, preemptions and KV usage per decode instance and per data-parallel engine (`balance`). |
| `src/pdcluster/metrics.py` | Prometheus snapshots, before/after deltas, gauge sampling, NIXL transfer summary; Prometheus config for dashboards. |
| `scripts/vllm_cpu.sh` | Runs the `vllm` CLI (`bench serve`, `bench sweep plot`) from vLLM's CPU image when vLLM is not installed (locally). |
| `scripts/dashboards.sh` | Prometheus + Grafana with vLLM's own dashboard for a running topology (`configs/observability/`). |
| `src/pdcluster/costs.py` | Spend ledger (`costs/ledger.csv`) with a hard $100 guard and a $25 contingency warning. |
| `src/pdcluster/runpod.py` | Budget-guarded RunPod pod lifecycle: dry run by default, server-side stop deadline, cost recorded on terminate. |
| `scripts/preflight.sh` | On a GPU host: records the host CPU, checks driver, GPUs, and that vLLM/NIXL versions inside the image match `versions.env`. |
| `scripts/nixl_tcp_check.sh` | Runs NIXL's upstream `basic_two_peers.py` (unmodified) over UCX TCP, CPU or GPU memory, same host or cross-host. |
| `scripts/auto_shutdown.sh` | In-machine watchdog that stops the pod/VM after N minutes. |
| `scripts/phase1_session.sh` | The whole Phase 1 GPU session in one command; produces `runs/<session>.tar.gz`. |
| `scripts/phase3_session.sh` | The whole Phase 3 GPU session: equivalence, KV probe and benchmark sweeps for 1P1D and the aggregated baseline, both models. |
| `scripts/phase5_session.sh` | The whole Phase 5 GPU session: hardware ceilings, transport variants, sweeps on the fastest verified transport, repeats, equivalence controls. |
| `scripts/phase6_session.sh` | The whole Phase 6 GPU session: 4 aggregated data-parallel engines vs 1 prefill + 3 decode on one 4-GPU pod (8B; `decode_heavy`, then `sharegpt`), with a KV probe, saturation checks, a repeated midpoint and per-engine balance. |
| `scripts/lib/session.sh` | Helpers shared by the session scripts: step records, time budget, engine start/stop, benchmark steps, archive. |
| `scripts/hw_bandwidth.py` | On a GPU host: peer-access flags and copy bandwidth between the GPUs and between host and each GPU (torch from the vLLM image). |
| `scripts/remote.sh` | Push the repo to a GPU host, run a command detached, pull `runs/` back (plain SSH). |

What is deliberately not reimplemented:
- the inference engine and KV connector (vLLM `NixlConnector`) and the transfer library
  (NIXL/UCX);
- the transport check (NIXL's own example) and the baseline P/D proxy (vLLM's reference proxy);
- the load generator and its latency statistics (`vllm bench serve`), plotting
  (`vllm bench sweep plot`) and dashboards (vLLM's Grafana dashboard).

## Environments and dependencies

| | Local development | GPU hosts |
| --- | --- | --- |
| Where | Windows + WSL2 Ubuntu (no NVIDIA GPU) | RunPod pods / AWS instances |
| Python | venv outside the repo, Python 3.12 | Python inside `vllm/vllm-openai:v0.35.0` (pinned by digest) |
| Dependencies | `requirements/dev.txt` (pinned with `uv pip compile`) | Only what the image ships: vLLM, NIXL, UCX, CUDA, torch |
| Project code | Installed editable (`-e .`) | Copied over SSH, run with `PYTHONPATH=src` |

The project's runtime dependencies (`fastapi`, `uvicorn`, `httpx`, `pyyaml`, `prometheus-client`)
are all already in the vLLM image, so nothing is installed on GPU hosts. GPU packages (vLLM,
NIXL, UCX, CUDA, torch) are never installed in the local venv; locally they only ever run
inside Docker containers.

## Local setup (WSL2 Ubuntu)

Prerequisites: WSL2 Ubuntu with Python 3.12 (Ubuntu 24.04 default) and
[uv](https://docs.astral.sh/uv/).

```bash
# Install uv once (user-local, no sudo)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create the virtual environment outside the repository
uv venv --python 3.12 /mnt/d/36_portfolio/venvs/disaggregated_llm_inference_venv

# Activate it (every new shell)
source /mnt/d/36_portfolio/venvs/disaggregated_llm_inference_venv/bin/activate

# Install the exact pinned dev dependencies (includes the project in editable mode)
cd /mnt/d/36_portfolio/disaggregated-llm-inference
uv pip sync requirements/dev.txt
```

To change dev dependencies, edit `requirements/dev.in`, then re-lock and re-sync:

```bash
uv pip compile requirements/dev.in -o requirements/dev.txt --python-version 3.12
uv pip sync requirements/dev.txt
```

### Cursor connected to WSL

1. In Cursor run **Remote-WSL: Connect to WSL** (or `cursor .` from the WSL shell).
2. Open `/mnt/d/36_portfolio/disaggregated-llm-inference`.
3. The interpreter is preset in `.vscode/settings.json`
   (`/mnt/d/36_portfolio/venvs/disaggregated_llm_inference_venv/bin/python`). If Cursor does
   not pick it up, run **Python: Select Interpreter** and enter that path.

### Docker inside WSL

Locally, Docker runs `vllm bench serve` (vLLM's CPU image), the dashboards, and the optional
container NIXL check. Enable it in Docker Desktop: **Settings > Resources > WSL integration >
enable for Ubuntu**, then `docker info` works from WSL. If `docker` commands hang or return
"Internal Server Error", restart Docker Desktop (`docker desktop restart` from PowerShell).

Images used locally (pinned by digest in `configs/versions.env`, about 2.3 GB in total):

```bash
source configs/versions.env
docker pull "$VLLM_CPU_IMAGE" && docker pull "$PROMETHEUS_IMAGE" && docker pull "$GRAFANA_IMAGE"
```

## Everyday commands

```bash
python -m pytest -q          # unit tests + mock P/D end-to-end
ruff check src tests         # lint
```

### Local P/D walkthrough with the mock engine

```bash
pdcluster-launch render configs/topologies/mock_1p1d.yaml   # commands that would run
pdcluster-launch up configs/topologies/mock_1p1d.yaml --run-dir runs/mock
pdcluster-launch wait configs/topologies/mock_1p1d.yaml --timeout 30
pdcluster-smoke --prefill http://127.0.0.1:8100 --decode http://127.0.0.1:8200 \
    --model mock-llama --require-match
curl -s http://127.0.0.1:8200/metrics | grep '^vllm:'
pdcluster-kvprobe run configs/topologies/mock_1p1d.yaml --out runs/mock/kv_probe.json --repeats 2
pdcluster-kvprobe analyze runs/mock     # transfer fit, block size, added TTFT per length
pdcluster-launch down --run-dir runs/mock
```

### Local benchmark walkthrough (mock engines)

Same tools as on GPU hosts: `vllm bench serve` (from vLLM's CPU image) sends traffic through
vLLM's proxy to the mock prefill/decode pair, and `pdcluster-bench` records each point.
Methodology and output files: [docs/benchmarking.md](docs/benchmarking.md).

```bash
pdcluster-launch up configs/topologies/mock_1p1d.yaml --run-dir runs/mock_pd   # + router :8000
pdcluster-launch wait configs/topologies/mock_1p1d.yaml --timeout 30
scripts/dashboards.sh up configs/topologies/mock_1p1d.yaml   # optional: http://localhost:3000
pdcluster-bench run configs/topologies/mock_1p1d.yaml --out runs/bench/mock_pd \
    -w prefill_heavy -w decode_heavy --rates 4,inf --num-prompts 40
pdcluster-bench summarize runs/bench/mock_pd
scripts/vllm_cpu.sh bench sweep plot runs/bench/mock_pd --var-x request_throughput \
    --var-y p99_ttft_ms --col-by workload
scripts/dashboards.sh down
pdcluster-launch down --run-dir runs/mock_pd
```

Mock latencies are linear knobs, so these numbers say nothing about vLLM; they show that every
measurement path works. `configs/topologies/mock_agg.yaml` is the aggregated counterpart.

Render the real GPU commands (no GPU needed) to review exactly what a session will run:

```bash
pdcluster-launch render configs/topologies/2gpu_1p1d.yaml
pdcluster-launch render configs/topologies/2gpu_1p1d.yaml --kv-buffer-device cpu
pdcluster-bench run configs/topologies/2gpu_1p1d.yaml --out /tmp/x --dry-run   # bench commands
```

### Local NIXL transport check (Docker, CPU memory, no GPU)

Runs `scripts/nixl_tcp_check.sh` in a throwaway container with NIXL 1.5.2 and CPU-only
PyTorch. It validates the script and NIXL's UCX TCP path; GPU-memory transfers are only checked
on GPU hosts. From PowerShell (or WSL with Docker integration enabled, using `$PWD`):

```bash
docker run --rm -v "D:\36_portfolio\disaggregated-llm-inference:/w:ro" \
  -v "D:\36_portfolio\disaggregated-llm-inference\runs\local_nixl_check:/out" -e OUT_DIR=/out \
  python:3.12-slim bash -c "apt-get update -qq && apt-get install -y -qq curl && \
    pip install -q --index-url https://download.pytorch.org/whl/cpu torch && \
    pip install -q nixl==1.5.2 && bash /w/scripts/nixl_tcp_check.sh local cpu"
```

Expected: `PASS: NIXL READ over UCX (tcp,cuda_copy), cpu memory`, with the READ carried by
`tcp/eth0` (UCX emulates one-sided reads over TCP in software, "software emulation"). The
`cuda_copy is not available` warning is expected without a GPU.

### Budget

```bash
pdcluster-costs summary
pdcluster-costs check --rate 0.40 --hours 1.25   # exit 1 if it would break the $100 budget
```

Every rental goes through `pdcluster-runpod create` (which runs the same check) or a manual
`check`, and is recorded in `costs/ledger.csv` when terminated.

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
