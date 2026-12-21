# Phase 3 GPU session runbook (2-GPU pod, RunPod Secure Cloud)

Goal: measure disaggregation on real GPUs. For Llama 3.2 1B and Llama 3.1 8B, on one pod
with two GPUs and KV moving over NIXL/UCX TCP:

- check that disaggregated output is identical to aggregated output (greedy decoding);
- measure KV transfer time against prompt length, with KV staged in GPU or host memory, and
  turn it into a cost model;
- benchmark 1P1D against the aggregated baseline on the same two GPUs at the same request
  rates.

Status: **run on 2026-12-18** on 2x RTX 4090 (session `phase3-20261218T232403Z`, 96 min,
$3.19). Results: [phase3_results.md](phase3_results.md).

Everything is scripted in `scripts/phase3_session.sh`; it runs unattended for about 2 hours
after a 20-25 minute bring-up. **Renting the pod requires explicit approval before `--yes`.**

## What the session runs

Per model (1B first, then 8B), three engine configurations, each started once:

| Configuration | Steps | Output (`runs/<session>/<model>/...`) |
| --- | --- | --- |
| `agg`: one vLLM server, 2 data-parallel engines (`2gpu_agg_dp2.yaml`) | capacity probe (rate=inf), rate plan, sweep | `agg/probe`, `agg/plan.json`, `agg/sweep` |
| `pd_cuda`: 1P1D, KV buffer in GPU memory (`2gpu_1p1d.yaml`) | output equivalence (32 ShareGPT prompts x 128 tokens), KV probe, capacity probe, sweep | `pd_cuda/equivalence.json`, `pd_cuda/kv_probe.json`, `pd_cuda/sweep`, ... |
| `pd_cpu`: same, KV buffer in host memory | equivalence (4 built-in prompts), KV probe, probe + sweep of `prefill_heavy` only | `pd_cpu/...` |

Each configuration also writes `commands.txt` (the exact `vllm serve` commands),
`engine_info.txt` (what vLLM chose at startup) and `engines/*.log`. The session writes
`gpu.csv` (utilization, memory and power every 5 s), `kv_model.txt`/`kv_model.json`,
`sweeps.txt` and `summary.txt`.

**Rates.** Each sweep point lasts about 60 s of arrivals (`POINT_SECONDS`). The aggregated
sweep runs at 25/50/75/100% of its own probed capacity. The P/D sweeps reuse those rates so
both modes are compared at the same offered load, except rates above 1.25x the P/D
capacity: those are replaced by the P/D capacity itself (and lower points if fewer than
three remain), so an overloaded point cannot run for many minutes. `plan.json` records the
capacities and the chosen points.

**KV probe** (`pdcluster.kv_probe`): one request at a time, prompts of 64 to 8,000 random
tokens, 5 repeats each. Every prompt is served aggregated on the prefill instance and then
disaggregated, with prefix caches cleared before each, so each histogram delta is exactly one
request. It records NIXL transfer time and bytes, prefill time, both TTFTs, and whether the
outputs match.

**Engine settings.** No `--enforce-eager`: CUDA graphs and `torch.compile` are on, as in
normal vLLM serving. The first start of each configuration compiles (about 1-2 minutes; the
launcher waits up to 20 minutes).

## Pass criteria

| Step | Pass |
| --- | --- |
| `*/up` | all engines (and router) healthy |
| `pd_*/equivalence` | every request transfers KV and completes; `PASS` if all outputs equal the aggregated reference. `MISMATCH` means transfers worked but some greedy outputs diverged: `equivalence.json` has `first_divergence` per prompt. This is a finding, not a failure. |
| `pd_*/kv_probe` | every row has `kv_transfer_params` and at least one NIXL transfer |
| `*/probe`, `*/sweep` | every point completes (`bench.log` per point) |
| model checks | `engine_info.txt` shows the modeling backend (native `LlamaForCausalLM` or Transformers) and attention backend; `kv_model.txt` shows the block size inferred from transferred bytes |

## One-time preparation (free)

1. Hugging Face: on the `meta-llama/Llama-3.1-8B-Instruct` model page, accept the license
   (Phase 1 only needed 3.2 1B). The existing token and RunPod secret `hf_token` then cover it.
2. RunPod: SSH key, `hf_token` secret and API key exactly as in
   [phase1_runbook.md](phase1_runbook.md) (already done for Phase 1).
3. Balance: at least $7 on RunPod.

## Local rehearsal (free, about 10 minutes)

The same script against the mock engines, with `vllm bench serve` from vLLM's CPU image
(Docker running). It checks the orchestration end to end; mock numbers mean nothing.

```bash
# In a WSL terminal, venv active
cd /mnt/d/36_portfolio/disaggregated-llm-inference
python3 -c 'import json; json.dump([{"conversations": [{"from": "human", "value": f"Question {i}: explain KV caches."}]} for i in range(8)], open("/tmp/sharegpt_small.json", "w"))'
MODELS=mock-llama PD_TOPOLOGY=configs/topologies/mock_1p1d.yaml \
  AGG_TOPOLOGY=configs/topologies/mock_agg.yaml SKIP_PREFLIGHT=1 SKIP_DOWNLOAD=1 \
  POINT_SECONDS=4 PROBE_PROMPTS=16 EQUIV_PROMPTS=4 SHAREGPT=/tmp/sharegpt_small.json \
  scripts/phase3_session.sh rehearsal-mock
```

## Session

Run in a WSL terminal from the repo root, venv active, `RUNPOD_API_KEY` exported. GPU types
to try, one command at a time (a refused create costs nothing; never chain creates with
`||`): `NVIDIA RTX A5000`, `NVIDIA RTX A4500`, `NVIDIA RTX A6000`, `NVIDIA L40S`,
`NVIDIA GeForce RTX 4090`. All have at least 24 GB, enough for the 8B model in BF16.

```bash
# 1. Budget check + dry run: review GPU, price, disk and stopAt (UTC)
pdcluster-runpod create --phase 3 --hours 3.25 --max-rate 1.85 --cloud SECURE --disk 60 \
    --gpu "NVIDIA RTX A5000"

# 2. Rent (after approval). Prints "created <POD_ID> ... at $X/hr", then "ready: ssh ..."
pdcluster-runpod create --phase 3 --hours 3.25 --max-rate 1.85 --cloud SECURE --disk 60 \
    --gpu "NVIDIA RTX A5000" --yes
POD=<POD_ID>
SSH="ssh root@<IP> -p <PORT> -i $HOME/.ssh/runpod_ed25519"

# 3. Copy the repo and run the session (about 2 h; safe to disconnect)
scripts/remote.sh push "$SSH"
scripts/remote.sh run  "$SSH" scripts/phase3_session.sh

# 4. Fetch results, then delete the pod (records the cost in costs/ledger.csv)
scripts/remote.sh pull "$SSH"
pdcluster-runpod terminate "$POD"
pdcluster-costs summary
```

Then check that the RunPod **Pods** page is empty.

**Time and cost.** `--hours 3.25` is RunPod's hard stop; with `--max-rate 1.85` the worst case
is $6.01, the top of the plan's $2-6 range. Expected: 25 min bring-up + about 2 h session +
pull, so about 2.5 billed hours: about $4.50 on 2x RTX 4090 ($1.78/hr in Phase 1), less on
A5000s.

**Built-in time budget.** The session skips remaining steps once 150 minutes have passed
(`SESSION_BUDGET_MIN`), which leaves time to pull before the 3.25 h stop even with a slow
bring-up. A skipped step is listed as `SKIPPED` in `summary.txt`. **Pull at least 5 minutes
before `stopAt`** whatever the session's state: stopping clears the container disk.

If the SSH connection drops, the session keeps running; reconnect with
`$SSH tail -f /root/pdcluster/runs/remote_run.log`.

## If something fails

- **8B download returns 401/403:** the 3.1 license is not accepted for the token's account.
  The 1B part of the session still runs; the 8B steps fail fast.
- **Engines never healthy, out of memory:** with CUDA graphs on, 8B needs a little more memory
  than with `--enforce-eager`. Check `engines/*.log`; rerun only the 8B part with
  `MODELS=meta-llama/Llama-3.1-8B-Instruct` after lowering `--gpu-memory-utilization` or
  `max_model_len` in the topology (edit locally, push again).
- **A sweep is slow or stuck:** benchmark points are skipped once done, so rerunning the
  session with the same name (`scripts/phase3_session.sh <SESSION_NAME>`) resumes probes and
  sweeps instead of repeating them. Engine starts, equivalence and the KV probe rerun.
- **NIXL transfers fail:** as in Phase 1, compare the `pd_cpu` and `pd_cuda` results and check
  `UCX_PROTO_INFO` lines in the engine logs.

Do not debug interactively on the pod beyond a few minutes; pull, terminate, analyse locally.

## After the session (local, free)

```bash
pdcluster-kvprobe analyze runs/<SESSION>                      # cost model tables
VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.kv_probe plot runs/<SESSION> \
    --out runs/<SESSION>/kv_probe.png
pdcluster-bench summarize runs/<SESSION>/Llama-3.1-8B-Instruct  # every point, one table
VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench sweep-plot \
    runs/<SESSION>/Llama-3.1-8B-Instruct --out results/phase3/Llama-3.1-8B-Instruct
```

`sweep-plot` runs `vllm bench sweep plot` three times, for p99 TTFT, p99 ITL and median
end-to-end latency against the offered rate. It reads only the `sweep` points, so the
capacity probes (rate=inf) are left out. It labels each configuration and gives it a fixed
colour, so the plots match the goodput plots.
