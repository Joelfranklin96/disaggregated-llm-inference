# Phase 5 GPU session runbook (2x RTX 4090, RunPod Secure Cloud)

Goal (from [project_plan.md](project_plan.md), Phase 5): on one pod with two RTX 4090s,

- find out which transport actually carries the KV between the two GPUs and how fast it can
  go on one host (hardware ceilings, transport variants T0-T3, optional T4);
- rerun the 1P1D and aggregated DP2 sweeps with the fastest verified transport, to see whether
  near-free transfer changes the Phase 3 conclusions (scored with the Phase 4 goodput tool
  against the predictions in [phase4_goodput.md](phase4_goodput.md));
- test why greedy P/D outputs diverge from the aggregated reference (controls C0-C5);
- measure within-session variance at four key points.

Status: **run on 2026-12-21** (session `phase5-20261221T074435Z`, 161 min, $5.09). Results:
[`phase5_results.md`](phase5_results.md). Since then, a dead engine fails the start step
within seconds instead of after `--timeout 1200`, and engine logs are line-buffered so the
UCX tables are complete. A rerun would need a new approval.

Everything is scripted in `scripts/phase5_session.sh` (shared helpers in
`scripts/lib/session.sh`, also used by the Phase 3 script). It runs unattended for about
2.4 hours after a 20-25 minute bring-up.

## What the session runs

Order, chosen so that the time budget skips the least important steps first:

| Step | What | Output (`runs/<session>/...`) |
| --- | --- | --- |
| 5a | `nvidia-smi topo -m` and `topo -p2p r`; `scripts/hw_bandwidth.py`: peer access flags, 512 MiB copy bandwidth (median of 5) GPU0<->GPU1, host<->GPU pinned and pageable | `hw/topology.txt`, `hw/hw_bandwidth.{txt,json}` |
| 5b | per model (8B, then 1B), per transport variant: engines, KV probe (8 lengths x 5 repeats, as Phase 3), then `pdcluster-transport verify` | `<model>/transport/<T>/{kv_probe.json,transport.txt,transport.json,engines/}` |
| select | fastest *verified* variant of the 8B (highest fitted bandwidth); T0 if none verifies | `summary.txt` line `transport/selected` |
| 5c+5e | 8B aggregated DP2 sweep at the Phase 3 rates, then 3 repeats of `sharegpt` 2.21 req/s and `prefill_heavy` 0.796 req/s | `<8B>/agg/{plan.json,sweep,repeat_1..3,repeats.csv}` |
| 5c+5e | 8B 1P1D on the selected transport: capacity probe, plan, sweep, the same repeats | `<8B>/pd_<T>/{probe,plan.json,sweep,repeat_1..3,repeats.csv}` |
| 5d | equivalence controls, 8B then 1B (below) | `<model>/equivalence/...` |
| 5c | 1B aggregated and 1P1D sweeps (no repeats), **last** | `<1B>/agg`, `<1B>/pd_<T>` |
| analysis | KV cost model over all variants, transport table, sweep tables, goodput, equivalence table | `kv_model.txt`, `transport.txt`, `sweeps.txt`, `goodput/`, `equivalence.txt`, `summary.txt` |

**Transport variants** (topology files next to `configs/topologies/2gpu_1p1d.yaml`; each
differs from T0 only in the settings shown, which `tests/test_topology.py` checks):

| Variant | File | Setting | Verified if every KV READ transport matches |
| --- | --- | --- | --- |
| T0 | `2gpu_1p1d.yaml` | `UCX_TLS=tcp,cuda_copy` (= Phase 3) | `^tcp/` and not `lo` |
| T1 | `2gpu_1p1d_t1_loopback.yaml` | `UCX_NET_DEVICES=lo` | `^tcp/lo$` |
| T2 | `2gpu_1p1d_t2_ucx_all.yaml` | `UCX_TLS=all`, KV in GPU memory | `^cuda_ipc/` |
| T3 | `2gpu_1p1d_t3_shm.yaml` | `UCX_TLS=sm,cuda_copy`, KV in host memory | `^(posix\|sysv\|cma\|knem\|xpmem)/` |
| T4 (optional, 8B only) | `2gpu_1p1d_t4_threads8.yaml` | T0 with 8 NIXL UCX threads instead of vLLM's default 4 | as T0 |

`pdcluster-transport verify` reads the `UCX_PROTO_INFO=y` tables in the engine logs: the
"remote memory read" rows on endpoints to another process are NIXL's KV READ. It also checks
that the KV probe moved 128 KiB (8B) or 32 KiB (1B) per token and fits transfer time =
latency + bytes / bandwidth. On the Phase 3 logs it reproduces the published numbers
(`tcp/eth0`, software emulation, 396/595 MB/s for the 8B, 400/645 MB/s for the 1B). A variant
that does not verify (UCX chose another path, or failed) is recorded with what UCX did
instead; nothing is forced.

**Rates.** The aggregated sweeps reuse Phase 3's `results/phase3/<model>/agg/plan.json`
(same rates and prompt counts, so they double as the cross-session repeatability check). The
P/D sweep plans from the same recorded capacities, limited by its own capacity probe: with
unchanged P/D capacity this gives exactly Phase 3's P/D rates (a unit test checks this on the
real files); if faster transport raises the capacity, more of the aggregated rates are kept.

**Equivalence controls** (32 ShareGPT prompts x 128 tokens, greedy, seed 0, top-2 logprobs
keyed by token id; prefix caches cleared before each request except under load):

| Control | Engines | Compares | Report |
| --- | --- | --- | --- |
| C0 | `2gpu_1p1d.yaml` (T0, compiled) | P/D vs prefill instance (= Phase 3's check, now with logprobs) | `C0_compiled/report.json` |
| C3 | `2gpu_1p1d_eager.yaml` | the same with `--enforce-eager` on both engines | `C3_eager/report.json` |
| C1 | `2gpu_agg_x2.yaml` (two single-GPU servers) | GPU0 vs GPU1 | `C1.json` |
| C2 | same engines | GPU0 idle (side A of C1) vs GPU0 under 16 concurrent `decode_heavy` requests | `C2.json`, `C2_load.log` |
| C4 | all reports | side A's top-1 minus top-2 logprob margin at the first differing token, and whether side B chose side A's runner-up | `margins` in each report, `equivalence.txt` |
| C5 (optional) | `2gpu_agg_x2_batch_invariant.yaml` | C1 and C2 with `VLLM_BATCH_INVARIANT=1` | `C5/C1.json`, `C5/C2.json` |

C5 was checked in the vLLM 0.35 source (CPU image), not on hardware: sm_8x GPUs get Triton
batch-invariant matmuls and `FLASH_ATTN` (Phase 3's attention backend) supports the mode. If
the engines fail to start, the step records FAIL and the session continues.

**Engine settings** are Phase 3's (CUDA graphs and `torch.compile` on, `--seed=0`,
`--gpu-memory-utilization=0.85`) except C3 (eager) and C5 (batch invariant).

## Pass criteria

| Step | Pass |
| --- | --- |
| `*/transport/<T>/path` | `VERIFIED`, or `NOT VERIFIED` with `transport.txt` showing what UCX chose instead (a finding for T1-T3, a failure only for T0) |
| `*/agg/*`, `*/pd_*/*` | every probe, sweep and repeat point completes with 0 failed requests |
| `*/equivalence/*` | every request completes. `MATCH` or `MISMATCH` are both findings; the report holds the first differing character and token, and the margins |
| `C2` | `INVALID` means the background load ended before the comparison did (raise `C2_PROMPTS`) |
| repeats | `repeats.txt`: coefficient of variation of throughput, TTFT p50/p99, ITL p99 and the share of requests with a gap above 100 ms |

**Reading C4.** A margin is in nats (natural-log probability). Near-tie flips show as small
margins (a few hundredths to a few tenths) with side B choosing side A's runner-up; margins of
several nats, or B choosing a token outside A's top 2, would point to a KV or protocol bug
and must be investigated before any P/D result is trusted.

## One-time preparation (free)

Already done for Phases 1 and 3: Hugging Face licences for both models, RunPod SSH key,
`hf_token` secret and API key ([phase1_runbook.md](phase1_runbook.md)). Balance: at least $8
on RunPod.

## Local rehearsal (free, about 40 minutes)

The same script against mock engines, with `vllm bench serve` from vLLM's CPU image (Docker
running). Two mock "models" exercise the 8B path and the 1B path; a recorded plan for the
first exercises plan reuse, the second plans from its own probe. `mock_agg_x2.yaml` makes the
second engine flip tokens from position 40, so the divergence and margin report has content.
Mock numbers mean nothing, and the transport checks report `NOT VERIFIED` (mocks print no UCX
tables), so the selection falls back to T0. Locally every benchmark point starts a CPU-image
container, which accounts for most of the time. Rehearsed on 2026-12-21: every step passed
(37 min).

```bash
# In a WSL terminal, venv active
cd /mnt/d/36_portfolio/disaggregated-llm-inference
python3 -c 'import json; json.dump([{"conversations": [{"from": "human", "value": f"Question {i}: explain KV caches."}]} for i in range(8)], open("/tmp/sharegpt_small.json", "w"))'
mkdir -p /tmp/p5_plans/mock-llama/agg
python3 -c 'import json; w = {"sharegpt": [2, 8], "prefill_heavy": [1, 6], "decode_heavy": [1, 6]}; json.dump({"capacity": {k: 2 * v[0] for k, v in w.items()}, "workloads": {k: [{"rate": r, "num_prompts": n}] for k, (r, n) in w.items()}}, open("/tmp/p5_plans/mock-llama/agg/plan.json", "w"))'
MODELS="mock-llama mock-small" PLAN_DIR=/tmp/p5_plans SKIP_PREFLIGHT=1 SKIP_DOWNLOAD=1 SKIP_HW=1 \
  PD_TOPOLOGY_OVERRIDE=configs/topologies/mock_1p1d.yaml \
  AGG_TOPOLOGY=configs/topologies/mock_agg.yaml X2_TOPOLOGY=configs/topologies/mock_agg_x2.yaml \
  X2_BI_TOPOLOGY=configs/topologies/mock_agg_x2.yaml \
  POINT_SECONDS=4 PROBE_PROMPTS=16 EQUIV_PROMPTS=4 EQUIV_TOKENS=64 \
  SHAREGPT=/tmp/sharegpt_small.json KV_PROBE_ARGS="--repeats 1 --lengths 64,100,256,600" \
  REPEATS=2 REPEAT_POINTS="sharegpt:2:8 prefill_heavy:1:6" \
  C2_CONCURRENCY=4 C2_PROMPTS=400 C2_RAMP_S=10 SESSION_BUDGET_MIN=60 \
  scripts/phase5_session.sh rehearsal-phase5
```

`scripts/hw_bandwidth.py` needs CUDA; in the CPU image it only checks that it starts and
exits with code 3: `VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh scripts/hw_bandwidth.py`.

## Session

Run in a WSL terminal from the repo root, venv active, `RUNPOD_API_KEY` exported
(`read -rs RUNPOD_API_KEY && export RUNPOD_API_KEY`). **RTX 4090 only** (project decision):
if no 2x RTX 4090 Secure Cloud pod is available, wait and retry later.

```bash
# 1. Budget check + dry run: review GPU, price, disk and stopAt (UTC)
pdcluster-runpod create --phase 5 --gpu "NVIDIA GeForce RTX 4090" --count 2 --cloud SECURE \
    --hours 3.5 --max-rate 1.85 --disk 60

# 2. Rent (only after the owner's approval). Prints "created <POD_ID> ...", then "ready: ssh ..."
pdcluster-runpod create --phase 5 --gpu "NVIDIA GeForce RTX 4090" --count 2 --cloud SECURE \
    --hours 3.5 --max-rate 1.85 --disk 60 --yes
POD=<POD_ID>
SSH="ssh root@<IP> -p <PORT> -i $HOME/.ssh/runpod_ed25519"

# 3. Copy the repo and run the session (about 2.4 h; safe to disconnect)
scripts/remote.sh push "$SSH"
scripts/remote.sh run  "$SSH" scripts/phase5_session.sh

# 4. Fetch results, then delete the pod (records the cost in costs/ledger.csv)
scripts/remote.sh pull "$SSH"
pdcluster-runpod terminate "$POD"
pdcluster-costs summary
```

Then check that the RunPod **Pods** page is empty.

**Time and cost.** Expected: 25 min bring-up + about 2.4 h session + pull, about 3 billed
hours at $1.78/hr = **about $5.30**. `--hours 3.5` is RunPod's hard stop: at most $6.23 at
$1.78/hr ($6.48 at the $1.85 rate cap). Budget before the session: $4.18 of $100 (actual:
2.86 h, $5.09).

**Built-in time budget.** Remaining steps are skipped once 165 minutes have passed
(`SESSION_BUDGET_MIN`; the plan says "about 180"). The budget is checked when a step starts,
and the longest late step (a 1B sweep) takes about 14 minutes, so 25 + 165 + 14 minutes still
leaves time to pull before the 3.5 h stop; 180 would not. A skipped step is listed as
`SKIPPED` in `summary.txt`. **Pull at least 5 minutes before `stopAt`** whatever the
session's state: stopping clears the container disk.

If the SSH connection drops, the session keeps running; reconnect with
`$SSH tail -f /root/pdcluster/runs/remote_run.log`.

## If something fails

- **A transport variant's engines do not start or transfers fail** (e.g. UCX refuses `lo`, or
  `sm` without a TCP fallback): recorded as `up FAIL` / `kv_probe FAIL` / `NOT VERIFIED`; the
  session moves on. The engine logs are in `<model>/transport/<T>/engines/`.
- **T2 does not choose `cuda_ipc`:** expected to be possible on GeForce cards without
  peer-to-peer; `transport.txt` shows the path UCX chose. Not forced.
- **C5 engines fail to start:** batch-invariant mode is unverified on hardware; recorded as
  FAIL, nothing else depends on it.
- **A sweep is slow or stuck:** completed benchmark points are skipped on a rerun with the
  same session name (`scripts/phase5_session.sh <SESSION_NAME>`); engine starts, KV probes and
  equivalence checks rerun. To rerun only part, combine `MODELS`, `VARIANTS`,
  `OPTIONAL_VARIANTS=` (empty), `SKIP_C5=1` and `SKIP_HW=1`.
- **Engines out of memory:** as in Phase 3, lower `--gpu-memory-utilization` in the topology
  locally and push again.

Do not debug interactively on the pod beyond a few minutes; pull, terminate, analyse locally.

## After the session (local, free)

```bash
S=runs/<SESSION>
pdcluster-kvprobe analyze $S                                   # all variants
for m in Llama-3.1-8B-Instruct Llama-3.2-1B-Instruct; do     # one plot per model
    VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.kv_probe plot $S/$m/transport \
        --by-topology --out $S/kv_probe_variants_$m.png
    VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench sweep-plot $S/$m \
        --out $S/$m                                           # latency vs rate, agg and pd_T0
done
pdcluster-bench goodput $S/*/agg/sweep $S/*/pd_*/sweep --out $S/goodput
VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench goodput-plot $S/goodput
pdcluster-bench repeats $S/Llama-3.1-8B-Instruct/agg/sweep $S/Llama-3.1-8B-Instruct/agg/repeat_*
pdcluster-smoke --summarize $S/*/equivalence/*/report.json $S/*/equivalence/C[12].json \
    $S/*/equivalence/C5/C[12].json
```

`goodput` must be given only `sweep` directories: repeats measure the same points again and
are summarised by `repeats` instead.
