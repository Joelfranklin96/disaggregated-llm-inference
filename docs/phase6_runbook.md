# Phase 6 GPU session runbook (4x RTX 4090, RunPod Secure Cloud)

Goal (from [project_plan.md](project_plan.md), Phase 6): when decode capacity rather than the
KV link is the limit, does giving 3 of 4 GPUs to decode (1P3D) beat or match 4 aggregated
engines (DP4) on throughput, and on goodput under the Phase 4 SLOs? The Phase 4 predictions
P6.1-P6.5 ([phase4_goodput.md](phase4_goodput.md)) and their Phase 5 adjustments
([phase5_results.md](phase5_results.md), "What this changes for Phase 6") are scored
afterwards.

Status: **run on 2026-12-21** (pod `74qalexp9a55q2`, $5.52; session
`phase6-20261221T145440Z`, 41 minutes, every step passed). Results:
[phase6_results.md](phase6_results.md). Before the session it was rehearsed locally against
mock engines (`mock_agg`, `mock_1p3d`): every step passed in 16 minutes. The router spread
requests 13-14 of 40 to each of the three decoders, and the T0 path check reported NOT
VERIFIED as expected, because mock engines have no UCX.

Everything is scripted in `scripts/phase6_session.sh` (shared helpers in
`scripts/lib/session.sh`, as in Phases 3 and 5). It runs unattended for about 60-75 minutes
after a 10-15 minute bring-up.

## What the session runs

Model: Llama-3.1-8B-Instruct only. Workloads: `decode_heavy` (primary), then `sharegpt`
(secondary), in that order within each topology.

| Step | What | Output (`runs/<session>/<8B>/...`) |
| --- | --- | --- |
| setup | preflight (GPUs, driver, CPU model), datasets, `nvidia-smi topo -m` and `topo -p2p r` (4-GPU PCIe layout; pairs may cross sockets), 8B download | `../preflight.txt`, `../hw/topology.txt` |
| agg_dp4 | `4gpu_agg_dp4.yaml`: one server, 4 data-parallel engines. Per workload: 256-request capacity probe (rate=inf), saturation check, rates at 25/50/75/100% of capacity, sweep, one repeat of the 50% point | `agg_dp4/{commands.txt,engine_info.txt,probe,plan_<w>.json,sweep,repeat_1,repeats.csv,engines/}` |
| pd_1p3d | `4gpu_1p3d.yaml`: prefill on GPU0, decode on GPUs 1-3, KV over TCP (T0), proxy round-robin over the 3 decoders. KV probe first (8 lengths x 5 repeats, prefill-0 to decode-0), then per workload: probe, agg_dp4's rates capped at 1.25x its own capacity, sweep, repeat of the midpoint. Then `pdcluster-transport verify` on the UCX tables | `pd_1p3d/{kv_probe.json,transport.txt,...}` as agg_dp4 |
| analysis | KV cost model (link speed of this pod), sweep tables, goodput (Phase 4 SLO grid), per-engine balance, repeat spread | `../kv_model.txt`, `../transport.txt`, `../sweeps.txt`, `../goodput/`, `../balance.{txt,csv}`, `../repeats.txt`, `../summary.txt` |

**Why the KV probe runs on the 1P3D engines.** The plan asks for one T0 KV probe at the start
of the session, because Phase 5 showed the TCP speed depends on the pod (689-700 MB/s vs
396-400 MB/s in Phase 3). Running it on the 1P3D engines, right before their sweeps, measures
the same link on the same pod without an extra engine launch.

**KV cache size, pinned.** In Phase 5 the 8B P/D decode cache was 28,352 tokens on cold-compile
launches and 32,896 on warm ones, while aggregated engines always had 27,136. The vLLM 0.35
source and the Phase 5 logs explain why. Aggregated engines use vLLM's *extensible KV cache*
and commit it after warmup ("Extended KV cache to 424 blocks (3.31 GiB)"). P/D engines switch
it off, because NIXL transfers within a host need an IMEX channel for it ("Extensible KV cache
off: without an IMEX channel ..."), and size the cache from a profiling estimate instead,
which varied between launches. Both Phase 6 topologies therefore set
`--kv-cache-memory-bytes=3556769792` on every engine: 424 blocks of 64 tokens (27,136 tokens,
3.31 GiB), the size every aggregated 8B engine had in Phases 3 and 5. vLLM then reserves exactly
that and skips both the estimate and the extensible cache. Every engine of both topologies
gets the same capacity, and DP4's engines match the Phase 3/5 DP2 engines that the
predictions scale from. `engine_info.txt` records "reserved 3.31 GiB memory for KV Cache as
specified by kv_cache_memory_bytes" for each engine.

What this means for the predictions: P6.1 assumed 28,352 tokens per P/D decoder; with 27,136
the KV-bound 1P3D capacity estimate scales down by about 4% (about 3.1-3.25 req/s instead of
3.2-3.4, against DP4's predicted 4.1). Phase 5's warm-launch estimate of 3.7-4.1 req/s relied
on 32,896 tokens per decoder, which DP4's engines never had. This is a hypothesis adjustment,
not a result; the original predictions stay as written.

**Rates.** DP4 plans from its own probe. 1P3D uses DP4's capacities limited by its own probe
(`pdcluster-bench plan --limit`), as Phase 3 did: the same offered loads, with rates above
1.25x 1P3D's capacity replaced by its capacity. The repeated midpoint is the plan's second of
four points (the 50% rate) for both topologies, so the two repeats share a rate when 1P3D's
plan keeps it.

**Engine settings** are Phase 5's (CUDA graphs and `torch.compile` on, `--seed=0`,
`max_model_len` 8192, BF16) apart from the pinned KV cache, which replaces
`--gpu-memory-utilization=0.85`.

## Pass criteria (from the plan)

| Step | Pass |
| --- | --- |
| `*/up` | both topologies healthy (all engines and the proxy) |
| `*/probe`, `*/sweep`, `*/repeat` | every point completes with 0 failed requests (`sweeps.txt`, `fail` column) |
| `*/probe_saturated` | `SATURATED`: requests queued at rate=inf (peak `*_max_waiting` > 0) |
| `pd_1p3d/path` | `VERIFIED` (KV READs over `tcp/`, not `lo`) |
| balance | `balance.txt` lists requests, preemptions, mean running requests and peak KV usage per decode instance and per DP engine |

## One-time preparation (free)

Done for earlier phases: Hugging Face licence for the 8B, RunPod SSH key, `hf_token` secret and
API key ([phase1_runbook.md](phase1_runbook.md)). RunPod balance: at least $10.

## Local rehearsal (free, about 15 minutes)

The same script against mock engines (`mock_agg.yaml` stands in for DP4, `mock_1p3d.yaml` for
1P3D), with `vllm bench serve` from vLLM's CPU image (Docker running). Mock numbers mean
nothing; the transport check reports `NOT VERIFIED` because mocks print no UCX tables.

```bash
cd /mnt/d/36_portfolio/disaggregated-llm-inference
source /mnt/d/36_portfolio/venvs/disaggregated_llm_inference_venv/bin/activate
MODEL=mock-llama SKIP_PREFLIGHT=1 SKIP_DOWNLOAD=1 SKIP_HW=1 \
  AGG_TOPOLOGY=configs/topologies/mock_agg.yaml PD_TOPOLOGY=configs/topologies/mock_1p3d.yaml \
  POINT_SECONDS=4 PROBE_PROMPTS=16 KV_PROBE_ARGS="--repeats 1 --lengths 64,100,256,600" \
  scripts/phase6_session.sh rehearsal-phase6
```

## Session

Run in a WSL terminal from the repo root, venv active, `RUNPOD_API_KEY` exported
(`read -rs RUNPOD_API_KEY && export RUNPOD_API_KEY`). **RTX 4090 only** (project decision):
if no 4x RTX 4090 Secure Cloud pod is available, wait and retry later; no substitute GPU.

```bash
# 1. Budget check + dry run: review GPU, price, disk and stopAt (UTC)
pdcluster-runpod create --phase 6 --gpu "NVIDIA GeForce RTX 4090" --count 4 --cloud SECURE \
    --hours 2.5 --max-rate 3.9 --disk 60

# 2. Rent (only after the owner's approval). Prints "created <POD_ID> ...", then "ready: ssh ..."
pdcluster-runpod create --phase 6 --gpu "NVIDIA GeForce RTX 4090" --count 4 --cloud SECURE \
    --hours 2.5 --max-rate 3.9 --disk 60 --yes
POD=<POD_ID>
SSH="ssh root@<IP> -p <PORT> -i $HOME/.ssh/runpod_ed25519"

# 3. Copy the repo and run the session (about 75 min; safe to disconnect)
scripts/remote.sh push "$SSH"
scripts/remote.sh run  "$SSH" scripts/phase6_session.sh

# 4. Fetch results, then delete the pod (records the cost in costs/ledger.csv)
scripts/remote.sh pull "$SSH"
pdcluster-runpod terminate "$POD"
pdcluster-costs summary
```

Then check that the RunPod **Pods** page is empty.

**Time and cost.** The 4x RTX 4090 price is not known yet; the plan estimates about $3.56/hr
(twice Phase 5's $1.78/hr for 2 GPUs). The dry run checks the budget at the $3.90 cap but
cannot show the real price: RunPod returns it only when the pod is created (`created ... at
$X/hr`). If it is above the cap, `create` terminates the pod at once, so only seconds are
billed. `stopAt` is recomputed when `--yes` runs. Expected: 10-15 min bring-up + about
75 min session + pull, about 1.75-2 billed hours = **about $6-7.50**. `--hours 2.5` is
RunPod's hard stop: at most $9.75 at the $3.90 cap. Budget before the session: $9.27 of $100.

**Built-in time budget.** Remaining steps are skipped once 100 minutes have passed
(`SESSION_BUDGET_MIN`). The budget is checked when a step starts, and the longest late step (a
`sharegpt` sweep) takes about 6 minutes, so 15 + 100 + 6 minutes leaves time to pull before
the 2.5 h stop. A skipped step is listed as `SKIPPED` in `summary.txt`. `sharegpt` comes after
`decode_heavy` in each topology, so the primary workload is measured first. **Pull at least 5
minutes before `stopAt`** whatever the session's state: stopping clears the container disk.

If the SSH connection drops, the session keeps running; reconnect with
`$SSH tail -f /root/pdcluster/runs/remote_run.log`.

## If something fails

- **An engine does not start** (for example out of memory with the pinned KV cache): the
  launcher stops waiting as soon as an engine process exits and prints the last log lines;
  the step records `up FAIL` and the session moves on to the other topology. Logs are in
  `<config>/engines/`. A fix (for example a smaller `--kv-cache-memory-bytes` in both
  topology files) needs a rerun of that topology: completed benchmark points are skipped on a
  rerun with the same session name (`scripts/phase6_session.sh <SESSION_NAME>`).
- **The probe does not saturate** (`NOT SATURATED`): the planned rates are then lower bounds on
  capacity; report it, do not rerun without approval.
- **A 4-GPU pod is not available:** `create` refuses at no cost; retry later.

Do not debug interactively on the pod beyond a few minutes; pull, terminate, analyse locally.

## After the session (local, free)

```bash
S=runs/<SESSION>
m=Llama-3.1-8B-Instruct
pdcluster-kvprobe analyze $S                                   # this pod's TCP link speed
pdcluster-bench goodput $S/$m/agg_dp4/sweep $S/$m/pd_1p3d/sweep --out $S/goodput
VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench goodput-plot $S/goodput
VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench sweep-plot $S/$m --out $S/$m
pdcluster-bench balance $S/$m --out $S/balance.csv             # per decoder / DP engine
pdcluster-bench repeats $S/$m/agg_dp4/sweep $S/$m/agg_dp4/repeat_1
pdcluster-bench repeats $S/$m/pd_1p3d/sweep $S/$m/pd_1p3d/repeat_1
python3 results/phase5/scripts/itl_stalls.py $S                # gaps above 50/100 ms
```

`goodput` must be given only `sweep` directories: the repeat measures a point again and is
summarised by `repeats`. Then copy the evidence worth committing into `results/phase6/`
(text, CSV, PNG; engine logs and per-point `bench.json` stay in `runs/`), scan it for secrets,
score P6.1-P6.5 in `docs/phase6_results.md`, and give the owner commit commands.
