# Disaggregated Prefill/Decode LLM Inference on vLLM + NIXL

Prefill (prompt processing, compute-bound) and decode (token generation, memory-bandwidth-bound)
run on separate vLLM instances, possibly on different GPU types. The KV cache produced by
prefill is transferred to the decode instance with NIXL (UCX over TCP). A custom router
schedules requests across prefill and decode pools and is evaluated against round-robin.

Project constraints: $100 total cloud budget, no local NVIDIA GPU. All logic is developed and
tested locally against a mock engine; GPU time is rented only for short, scripted sessions.

**Status:** Phase 1 (foundations) complete. Validated on hardware on 2026-12-16 (2x RTX 4090):
vLLM 1P1D with KV transfer over NIXL/UCX TCP, with decode outputs identical to
non-disaggregated outputs. See [docs/phase1_results.md](docs/phase1_results.md).

## How the pieces fit

```mermaid
flowchart LR
    Client --> Router["Router (Phase 4)"]
    Router -->|"1. prefill, max_tokens=1"| P["vLLM prefill (kv_producer)"]
    P -->|"kv_transfer_params"| Router
    Router -->|"2. decode + kv_transfer_params"| D["vLLM decode (kv_consumer)"]
    D -->|"3. pull KV blocks via NIXL / UCX TCP"| P
```

| Component | Purpose |
| --- | --- |
| `configs/versions.env` | Pinned GPU stack: vLLM image digest, expected vLLM/NIXL/UCX/CUDA versions, driver floor, models. |
| `configs/topologies/*.yaml` | Declarative description of nodes and engine instances (role, GPUs, ports, NIXL side channel). |
| `src/pdcluster/topology.py` | Validates a topology and turns each instance into its `vllm serve ... --kv-transfer-config` command. |
| `src/pdcluster/launcher.py` | `render / up / wait / down` for a topology on one node; logs and PIDs go to a run directory. |
| `src/pdcluster/protocol.py` | The P/D request rewrite from vLLM's reference proxy (prefill body, decode body). Shared by the smoke client and the router. |
| `src/pdcluster/mock_engine.py` | CPU-only stand-in for a vLLM OpenAI server: same P/D protocol, simulated KV pull between instances, vLLM-named Prometheus metrics. Lets the launcher, smoke client and router be tested without a GPU. |
| `src/pdcluster/pd_smoke.py` | Sends prompts through prefill -> decode and compares with a non-disaggregated reference. |
| `src/pdcluster/costs.py` | Spend ledger (`costs/ledger.csv`) with a hard $100 guard and a $25 contingency warning. |
| `src/pdcluster/runpod.py` | Budget-guarded RunPod pod lifecycle: dry run by default, server-side stop deadline, cost recorded on terminate. |
| `scripts/preflight.sh` | On a GPU host: checks driver, GPUs, and that vLLM/NIXL versions inside the image match `versions.env`. |
| `scripts/nixl_tcp_check.sh` | Runs NIXL's upstream `basic_two_peers.py` (unmodified) over UCX TCP, CPU or GPU memory, same host or cross-host. |
| `scripts/auto_shutdown.sh` | In-machine watchdog that stops the pod/VM after N minutes. |
| `scripts/phase1_session.sh` | The whole Phase 1 GPU session in one command; produces `runs/<session>.tar.gz`. |
| `scripts/remote.sh` | Push the repo to a GPU host, run a command detached, pull `runs/` back (plain SSH). |

What is deliberately not reimplemented: the inference engine and KV connector (vLLM
`NixlConnector`), the transfer library (NIXL/UCX), the transport check (NIXL's own example),
and later the load generator (`vllm bench serve`) and dashboards (vLLM's Grafana example).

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

Docker is only needed locally for the optional container NIXL check. Enable it in
Docker Desktop: **Settings > Resources > WSL integration > enable for Ubuntu**, then
`docker info` works from WSL. Without it, use `docker` from PowerShell.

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
pdcluster-launch down --run-dir runs/mock
```

Render the real GPU commands (no GPU needed) to review exactly what a session will run:

```bash
pdcluster-launch render configs/topologies/2gpu_1p1d.yaml
pdcluster-launch render configs/topologies/2gpu_1p1d.yaml --kv-buffer-device cpu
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
