# Phase 1 GPU session runbook (2-GPU pod, RunPod Secure Cloud)

Goal: first validation on real hardware of the pinned stack, NIXL over UCX TCP, and vLLM 1P1D
disaggregation with the 1B model. Everything below is scripted; the pod only runs for
`phase1_session.sh` (about 2 minutes of work after a 20-25 minute bring-up).

Status: **completed 2026-12-16** on 2x RTX 4090, all checks passed, $0.99. See
[phase1_results.md](phase1_results.md). This runbook is kept as the template for later
sessions.

Budget: set `--max-rate` (USD/hr for the whole pod) and `--hours` (server-side stop deadline)
so that `max-rate x hours` fits the approved amount; `create` refuses anything that would break
the $100 total. **Requires explicit approval before `--yes`.**

## One-time preparation (free)

1. Hugging Face: accept the licenses for `meta-llama/Llama-3.2-1B-Instruct` and
   `meta-llama/Llama-3.1-8B-Instruct`, then create a read token.
2. RunPod: add credit; in **Secrets** create `hf_token` holding the Hugging Face token (the
   pod receives it as `HF_TOKEN`; it never appears in this repo or in shell history).
3. SSH key (WSL), dedicated to short-lived pods, no passphrase:
   `ssh-keygen -t ed25519 -f ~/.ssh/runpod_ed25519 -C runpod-pdcluster -N ""`, then add
   `~/.ssh/runpod_ed25519.pub` under RunPod **Settings > SSH Public Keys**. RunPod injects it
   as `PUBLIC_KEY`; the pod bootstrap in `src/pdcluster/runpod.py` installs and starts `sshd`
   with it.
4. RunPod API key (**Settings > API Keys**, scope **Pods: Read + Write**), exported only in
   the current WSL shell: `read -rs RUNPOD_API_KEY && export RUNPOD_API_KEY`

## Choosing where to rent

- **Use Secure Cloud.** Community Cloud pods are not guaranteed a public IP, and
  `scripts/remote.sh` needs direct SSH (`22/tcp` on a public IP) to copy files.
- **Capacity is the main constraint.** A refused create (`400 ... no longer any instances
  available`) costs nothing. Try GPU types in order of preference, one command at a time:
  `NVIDIA RTX A5000`, `NVIDIA RTX A4500`, `NVIDIA RTX A6000`, `NVIDIA L40S`,
  `NVIDIA GeForce RTX 4090`. On 2026-12-16 only the 4090 was available as a 2-GPU pod.
- **Never chain creates with `||`.** If a pod is created but SSH never comes up, `create`
  exits non-zero and the next command would rent a second pod.
- **Keep `--min-cuda` at 13.0 or higher.** The image needs host driver >= 580; an older host
  would fail at startup instead of being refused for free.

## Session

Run from the repo root in WSL with the venv active and `RUNPOD_API_KEY` exported.

```bash
# 1. Budget check + dry run: review the request (image digest, GPUs, cloud, stopAt in UTC)
pdcluster-runpod create --phase 1 --hours 1.25 --max-rate 3.50 --cloud SECURE --gpu "NVIDIA RTX A5000"

# 2. Rent (after approval). Prints "created <POD_ID> ... at $X/hr", then after the image
#    pull (about 20-25 min) "ready: ssh root@<IP> -p <PORT>"
pdcluster-runpod create --phase 1 --hours 1.25 --max-rate 3.50 --cloud SECURE --gpu "NVIDIA RTX A5000" --yes
POD=<POD_ID>
SSH="ssh root@<IP> -p <PORT> -i $HOME/.ssh/runpod_ed25519"   # $HOME, not ~: it expands inside quotes

# 3. Copy the repo and run the session
scripts/remote.sh push "$SSH"
scripts/remote.sh run  "$SSH" scripts/phase1_session.sh

# 4. Fetch results, then delete the pod (records the cost in costs/ledger.csv)
scripts/remote.sh pull "$SSH"
pdcluster-runpod terminate "$POD"
pdcluster-costs summary
```

Then check that the RunPod console's **Pods** page is empty, and later compare the ledger
entry with the billing page (correct it with `pdcluster-costs add ... --cost` if needed).

**Pull before the deadline.** At `stopAt` RunPod stops the pod, and stopping clears the
container disk, which is where `runs/` lives. Pull at least 5 minutes before `stopAt`, even if
the session is still running (a partial pull is better than none).

**In-pod watchdog.** `scripts/auto_shutdown.sh MINUTES` stops the pod from inside. Only arm it
when its deadline would come *before* `stopAt` (for example on providers without a server-side
deadline); otherwise it adds a second way to cut the session short and nothing else.

If the SSH connection drops, the session keeps running; reconnect with
`$SSH tail -f /root/pdcluster/runs/remote_run.log`.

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

- **No `ready:` after about 15 minutes:** the SSH bootstrap probably failed. Terminate, and
  read the pod's logs in the RunPod console.
- **`Permission denied (publickey)`:** the key was not registered before the pod was created,
  or `-i` points to the wrong file.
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

## Cross-host TCP probe: dropped

The optional probe on cheap container hosts was dropped after this session. The pod's own
address was a private container IP (`172.19.0.2`); UCX advertises that address to its peer,
so NIXL over TCP between port-mapped container hosts would fail. Cross-node runs (Phase 5)
need hosts on one private network, as in the AWS single-subnet plan.
