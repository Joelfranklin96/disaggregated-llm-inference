# Phase 1 GPU session runbook (2x RTX A5000, RunPod Community)

Goal: first validation on real hardware of the pinned stack, NIXL over UCX TCP, and vLLM 1P1D
disaggregation with the 1B model. Everything below is scripted; the pod only runs for
`phase1_session.sh` (target < 45 min).

Budget: 2x A5000 Community is about $0.32/hr. The pod is created with `--max-rate 0.40` and a
server-side stop deadline of 1.25 h, so the worst case is about $0.50. **Requires explicit
approval before `--yes`.**

## One-time preparation (free)

1. Hugging Face: accept the licenses for `meta-llama/Llama-3.2-1B-Instruct` and
   `meta-llama/Llama-3.1-8B-Instruct`, then create a read token.
2. RunPod: add credit; in **Secrets** create `hf_token` holding the Hugging Face token (the
   pod receives it as `HF_TOKEN`; it never appears in this repo or in shell history).
3. SSH key (WSL), dedicated to short-lived pods:
   `ssh-keygen -t ed25519 -f ~/.ssh/runpod_ed25519 -C runpod-pdcluster`, then add
   `~/.ssh/runpod_ed25519.pub` under RunPod **Settings > SSH Public Keys**. RunPod injects it as `PUBLIC_KEY`; the pod bootstrap
   in `src/pdcluster/runpod.py` installs and starts `sshd` with it.
4. RunPod API key (**Settings > API Keys**), exported only in the current WSL shell:
   `read -rs RUNPOD_API_KEY && export RUNPOD_API_KEY`

## Session

Run from the repo root in WSL with the venv active.

```bash
# 1. Budget check + dry run: review the request (image digest, GPUs, stopAt)
pdcluster-runpod create --phase 1 --hours 1.25 --max-rate 0.40

# 2. Rent (after approval). Prints the pod id and "ready: ssh root@IP -p PORT ..."
pdcluster-runpod create --phase 1 --hours 1.25 --max-rate 0.40 --yes
POD=<pod id>
SSH="ssh root@<IP> -p <PORT> -i ~/.ssh/runpod_ed25519"

# 3. Copy the repo, arm the in-pod watchdog as a second safety net, run the session
scripts/remote.sh push "$SSH"
scripts/remote.sh run "$SSH" scripts/auto_shutdown.sh 70
scripts/remote.sh run "$SSH" scripts/phase1_session.sh

# 4. Fetch results, then delete the pod (records the cost in costs/ledger.csv)
scripts/remote.sh pull "$SSH"
pdcluster-runpod terminate "$POD"
pdcluster-costs summary
```

If the SSH connection drops, the session keeps running; reconnect with
`$SSH tail -f /root/pdcluster/runs/remote_run.log`.

After the session, compare the ledger entry with the RunPod billing page and correct it with
`pdcluster-costs add ... --cost` if needed.

## What the session checks, and the pass criteria

| Step | Pass criterion | Evidence |
| --- | --- | --- |
| preflight | driver >= 580, 2 GPUs visible, vLLM 0.35.0 and NIXL 1.5.2 inside the image | `preflight.txt` |
| nixl_cpu | upstream example reports `initiator Data verification passed` over `UCX_TLS=tcp,cuda_copy` | `nixl_check/initiator_cpu.log` |
| nixl_cuda | same with GPU memory on both sides (GPU0 -> GPU1) | `nixl_check/initiator_cuda.log` |
| smoke_cuda | both engines healthy; every prompt returns `kv_transfer_params` from prefill and completes on decode; outputs equal the reference | `smoke_cuda/smoke.json`, `decode_metrics.txt` (`vllm:nixl_*` counters > 0), engine logs |
| smoke_cpu | same with `kv_buffer_device=cpu` (KV staged in host memory) | `smoke_cpu/` |

`summary.txt` lists each step. A smoke result of "PASS (P/D output differs...)" means the
transfer worked but greedy outputs diverged; that is recorded and investigated in Phase 3,
not treated as a transport failure.

## If something fails

- **Driver below 580 / CUDA errors at import:** terminate immediately; re-create with
  `--min-cuda 13.2` (fewer but newer hosts).
- **`HF_TOKEN not set` or 401 on download:** check the `hf_token` secret and the license
  acceptance; the rest of the session still runs and reports.
- **NIXL check fails, vLLM smoke also fails:** transport problem. The logs contain
  `UCX_PROTO_INFO` output; check `UCX_TLS`, and whether the `cuda` variant fails while `cpu`
  passes (GPU memory over TCP needs `cuda_copy` staging).
- **Engines never become healthy:** see `smoke_*/prefill-0.log` / `decode-0.log` (the session
  prints the last 40 lines). Common causes: GPU memory (lower `--gpu-memory-utilization`),
  port in use, attention backend mismatch between P and D.

Do not start debugging interactively on the pod beyond a few minutes; pull the artifacts,
terminate, and analyse locally.

## Optional: cross-host TCP probe (separate approval, about $0.30)

Purpose: decide whether a cheaper provider can replace AWS for the Phase 5 H100 + L40S pair.
UCX advertises the container's own IP address to its peer, so NIXL over TCP only works when
the two hosts reach each other on those addresses (same private network, no NAT).

Procedure: two of the cheapest instances on the candidate provider, same pinned image, then

```bash
scripts/nixl_tcp_check.sh target <A address> cpu       # on host A
scripts/nixl_tcp_check.sh initiator <A address> cpu    # on host B
```

A pass means the provider is usable for Phase 5 cross-node runs; a failure (expected on
port-mapped container hosts) confirms the AWS single-subnet plan. Provider-specific
networking details are to be confirmed when this probe is approved.
