# Project plan: disaggregated prefill/decode inference on vLLM + NIXL

This is the authoritative plan for the project. It is self-contained: a new contributor (or
agent) should be able to continue from here without any earlier conversation. It records the
goal, the rules, what was done and measured, and what was decided and why.

**Last updated:** 2026-12-21. The revised seven-phase plan was approved by the project owner on
2026-12-19. **Phases 1-7 are complete.** The final synthesis is in
[docs/report.md](report.md) and required no additional rental. **Next action:** the owner
reviews and commits the final report and reconciles the ledger. No further experiment is
planned.

## 1. Goal

Measure when prefill/decode (P/D) disaggregation pays off, using vLLM's `NixlConnector` with
KV-cache transfer over NIXL/UCX. Prefill (prompt processing, compute-bound) and decode (token
generation, memory-bandwidth-bound) run on separate vLLM instances. The KV cache produced by
prefill is pulled by the decode instance.

The project's value is in measured, explained findings about inference engineering trade-offs,
not in building a large system. Phase 3 showed that, with KV forced over UCX TCP (about
400 MB/s), disaggregation loses to aggregated serving on TTFT and throughput but removes
decode stalls caused by long prefills. Phases 4-6 tested *why* (transport vs GPU allocation),
quantified the trade-off under latency SLOs, and investigated output equivalence.

## 2. Rules and constraints (apply to every phase)

**Budget and paid resources**
- **Strict total budget: $100** for everything (GPU rental, storage, networking). Spent so far:
  **$14.79**. `pdcluster-costs` enforces the $100 limit and warns at the $25 contingency.
- **Never provision any paid resource without the owner's explicit approval.** Always show a
  dry run first (`pdcluster-runpod create ...` without `--yes`) and wait for approval before
  `--yes`. Flag any spend above the estimates below before renting.
- Every rental has a server-side hard stop (`--hours`) and a rate cap (`--max-rate`). A pod
  whose rate exceeds `--max-rate` is terminated automatically by `pdcluster-runpod create`.
- After each session: pull results, terminate the pod (records the cost in
  `costs/ledger.csv`), and ask the owner to confirm the RunPod Pods page is empty and to
  reconcile the ledger with the RunPod billing page.

**Claims**
- Do not claim hardware validation is complete until it has been performed on actual
  hardware. Mock-engine rehearsals validate orchestration only.
- Label hypotheses as hypotheses. Do not over-claim from single 60 s benchmark points.

**Environments and dependencies**
- Local machine: Windows + WSL2 Ubuntu, **no NVIDIA GPU**. Repository at
  `D:\36_portfolio\disaggregated-llm-inference` (`/mnt/d/36_portfolio/disaggregated-llm-inference`
  in WSL).
- Python venv **outside the repository**: `/mnt/d/36_portfolio/venvs/disaggregated_llm_inference_venv`
  (Python 3.12). Activate with
  `source /mnt/d/36_portfolio/venvs/disaggregated_llm_inference_venv/bin/activate`.
- Dev dependencies are pinned in `requirements/dev.txt`, compiled from `requirements/dev.in`
  with `uv pip compile`. Keep dev dependencies separate from GPU dependencies.
- **Never install GPU-specific packages (vLLM, NIXL, UCX, CUDA, torch) in the local venv.**
  Locally they only run inside Docker (`scripts/vllm_cpu.sh` uses vLLM's CPU image, for
  example for `vllm bench serve`, `vllm bench sweep plot` and matplotlib plots).
- On GPU hosts everything runs inside the pinned `vllm/vllm-openai:v0.35.0` image (digest in
  `configs/versions.env`). The project code is copied over SSH and run with `PYTHONPATH=src`;
  nothing is installed.
- Don't reimplement what vLLM, NIXL or UCX already provide (engine, KV connector, transport,
  load generator, latency statistics, sweep plots, dashboards).

**Git and secrets**
- **The owner commits and pushes; agents never run `git add`, `git commit` or `git push`.**
  The repository is public on GitHub (`Joelfranklin96/disaggregated-llm-inference`), and the
  owner does not want Cursor listed as a contributor.
- At the end of a work item, give the owner the commands to run in a WSL terminal (say "open a
  WSL terminal / type `wsl`" first), with a plain-English commit message.
- Secrets are never written to files. The Hugging Face token lives in the RunPod secret
  `hf_token`. The RunPod API key is set only in the owner's WSL shell with
  `read -rs RUNPOD_API_KEY && export RUNPOD_API_KEY`. Scan new evidence files for tokens
  (`hf_`, `rpa_`, `RUNPOD_API_KEY=`, `HF_TOKEN=`) before asking the owner to commit them.

**Working notes for agents on this machine**
- The agent shell is PowerShell. Run Linux commands with `wsl -e bash -lc '...'`. Complex
  quoting (nested quotes, `$(...)`, inline `python3 -c`) breaks through PowerShell; write a
  script to `\\wsl.localhost\Ubuntu\tmp\<name>.sh` or `.py` and run `wsl -e bash /tmp/<name>.sh`.
- `runs/` is git-ignored; file-search tools may skip it, so use `ls`/`find` in WSL.
- If Docker commands hang or WSL reports "docker could not be found", restart Docker Desktop
  (`docker desktop restart` from PowerShell) and wait.
- Everyday checks: `python -m pytest -q` and `ruff check src tests` (venv active).

## 3. Pinned stack and hardware

| Component | Version |
| --- | --- |
| Image | `vllm/vllm-openai:v0.35.0`, pulled by digest (`configs/versions.env`) |
| vLLM / NIXL | 0.35.0 / 1.5.2 (`nixl-cu13`, bundled UCX 1.23.x) |
| CUDA / torch | 13.2 / 2.14.0+cu132; host driver >= 580 (observed 595.112.x) |
| Models | `meta-llama/Llama-3.2-1B-Instruct`, `meta-llama/Llama-3.1-8B-Instruct` (BF16, BF16 KV, TP1, `max_model_len` 8192) |
| GPUs | RunPod Secure Cloud, **RTX 4090 (24 GB, sm_89) only** for the remaining phases; PCIe, no NVLink |
| KV transfer | `NixlConnector`, prefill `kv_role=kv_producer`, decode `kv_role=kv_consumer`, UCX backend; Phase 3 forced `UCX_TLS=tcp,cuda_copy` |
| Router | vLLM's reference proxy `third_party/vllm/toy_proxy_server.py` (round-robin, supports several prefill and decode instances) |

Facts established on hardware: vLLM loads both models through its Transformers modeling
backend with FLASH_ATTN; KV blocks are 64 tokens; KV is 32 KiB/token (1B) and 128 KiB/token
(8B); `NixlConnector` switches the KV layout to `LBHNC`. At `--gpu-memory-utilization=0.85`
the 8B leaves only 3.5-4.4 GiB of KV cache per 24 GB GPU (27-31k tokens).

## 4. Status

| Phase | Status | Cost | Record |
| --- | --- | --- | --- |
| 1. Foundations and first hardware validation | complete (2026-12-16) | $0.99 | `docs/phase1_results.md`, `results/phase1/` |
| 2. Benchmark harness (local) | complete | $0 | `docs/benchmarking.md` |
| 3. Disaggregation and KV transfer cost | complete (2026-12-18) | $3.19 | `docs/phase3_results.md`, `results/phase3/`, `docs/phase3_runbook.md` |
| 4. Goodput under SLOs (local) | complete (2026-12-19) | $0 | `docs/phase4_goodput.md`, `results/phase4/` |
| 5. Intra-node transport, equivalence, repeatability | complete (2026-12-21) | $5.09 | `docs/phase5_results.md`, `results/phase5/`, `docs/phase5_runbook.md` |
| 6. 1P3D vs aggregated DP4, decode-heavy | complete (2026-12-21) | $5.52 | `docs/phase6_results.md`, `results/phase6/`, `docs/phase6_runbook.md` |
| 7. Final report | complete (2026-12-21) | $0 | `docs/report.md`, `README.md`, `results/phase7/` |

**Repository state at the time of writing:** Phases 1-6 are committed (`43e7918`).
Phase 7 adds the report and figures and updates the README and this plan for the owner's
review and commit. Check `git status` before starting new work.

**Owner actions outstanding:** reconcile the Phase 3 ($3.19, pod `hmf6giwn7m5aqn`), Phase 5
($5.09, pod `8nwu7gr9eunyzg`) and Phase 6 ($5.52, pod `74qalexp9a55q2`) ledger rows with the
RunPod billing page. The AWS GPU quota request from the old plan is no longer needed.

### Phase 3 findings that shaped the later phases

Full details and caveats: `docs/phase3_results.md`. Setup: one pod, 2x RTX 4090, 1P1D (one
prefill GPU, one decode GPU) vs one aggregated vLLM server with 2 data-parallel engines (DP2)
on the same GPUs; workloads `sharegpt`, `prefill_heavy` (4,096 in / 64 out), `decode_heavy`
(256 in / 1,024 out); CUDA graphs and `torch.compile` on.

1. **KV link speed:** 396-400 MB/s with KV staged in GPU memory, 595-645 MB/s staged in host
   memory, linear in bytes (R² >= 0.989). Transfer takes longer than recomputing the prefill
   at every prompt length up to 8,000 tokens: no break-even. P/D would need about
   0.8-1.8 GB/s.
2. **Capacity vs DP2:** `prefill_heavy` 12-29% (link-bound: capacity x KV bytes per request
   equals the link rate); `sharegpt` 63-72%; `decode_heavy` 56-65%. The decode-heavy loss is
   **not** the link (about 32 MiB per request, link at a tenth of capacity): one GPU does all
   decoding while the prefill GPU idles, and the 8B decode KV cache fills (89%).
3. **Decode stalls:** with GPU-staged KV, P/D had no inter-token gap above 50 ms in about
   2.5 million gaps. The aggregated 8B on `prefill_heavy` had about 210 ms stalls in 23-97% of
   requests (p99 ITL 213-218 ms), consistent with chunked-prefill interference.
4. **Host-staged KV:** faster on the wire and 35-52% more `prefill_heavy` capacity, but the
   host<->GPU copies run at about 2.7 GB/s inside engine steps on both sides. Added TTFT is the
   same as with GPU staging, and 8B decode sees 195-675 ms stalls.
5. **Output equivalence:** greedy P/D outputs equal the aggregated reference for 14/32 (1B)
   and 16/32 (8B) ShareGPT prompts; the KV probe's match flags are identical for GPU- and
   host-staged KV; Phase 1 (eager mode) matched 4/4 on prompts where Phase 3 (compiled) matched
   3/4. Hypothesis: compiled-path numerics flipping near-tie tokens, not KV corruption.
   **Unconfirmed.**
6. **Methodology gaps:** one 60 s run per point (no variance estimate); the 64-request
   capacity probe did not saturate aggregated engines on short-output workloads.

### Phase 5 findings that shape Phase 6

Full details: `docs/phase5_results.md`.

1. **Transport:** without GPU peer-to-peer access, UCX used TCP even with every transport
   allowed. Shared memory (`sm,cuda_copy`) cannot start under NIXL, because UCX finds no
   transport for active messages. **T0 (TCP over `eth0`) is the Phase 6 transport.**
2. **The TCP speed depends on the pod:** 689-700 MB/s against Phase 3's 396-400 MB/s, with the
   same GPUs and software. GPU-bound results reproduced (8B aggregated within 1-7%).
   Hypothesis: UCX's CPU-emulated reads ran faster on this host's CPU (Ryzen 9 7950X).
3. **Transport vs allocation, answered:** a 1.74x faster link improved P/D `prefill_heavy`
   capacity (+54% 8B, +75% 1B, as the Phase 4 model predicts) and TTFT, and lifted P/D's
   goodput wins from 20 to 37 of 540 cells, all on worst gap. It won no TPOT cell, and
   decode-bound capacity stayed below aggregated.
4. **The 8B P/D decode KV cache varied between launches** (28,352 tokens on cold-compile
   launches, 32,896 on warm ones; aggregated fixed at 27,136). It explains most of the +21%
   decode-heavy P/D capacity. Past it, vLLM preempts requests and P/D's gaps reach 1.9 s.
5. **Equivalence and repeatability are closed (owner's decision).** Divergences are
   batch-dependent numerics: two aggregated engines diverge alike, and batch-invariant mode
   makes them identical. Within a session, medians vary by under 3% and aggregated tails by
   up to 11%.

### Phase 6 findings for the final report

Full details: `docs/phase6_results.md`. Setup: one pod, 4x RTX 4090, 8B, 1P3D vs DP4, every
engine's KV cache pinned at 27,136 tokens; host AMD EPYC 7452 (2.35 GHz).

1. **1P3D neither beats nor matches DP4.** Capacity probes: 3.03 vs 4.52 req/s on
   `decode_heavy` (67%), 6.3 vs 15.8 on `sharegpt` (40%). Goodput: DP4 certainly best in 77
   of 180 SLO cells, 1P3D in 5 (all worst-gap cells).
2. **Decode-heavy is limited by the number of decoding GPUs:** at 1.13 req/s per decoding
   GPU, a P/D decoder and a DP4 engine fill their KV caches alike (83-85% vs 80-84%); the
   prefill GPU averaged 10% utilization. Inference: about 75% of DP4 in steady state, not
   the predicted 79-84%.
3. **The link was 335 MB/s** (slowest host CPU so far, slowest link so far), and about
   200 MB/s in total under concurrent transfers, which limits 1P3D's ShareGPT capacity
   (hypothesis consistent with the numbers).
4. **TTFT about 3x DP4's; ITL p99 lower at load** (25 vs 39-41 ms). P/D worst gaps were
   28-33 ms on decode-heavy (21-22 ms in Phase 5): per-engine pauses, larger on this host
   (hypothesis: the slower CPU). No 25 ms worst-gap SLO was met by either configuration.
5. **Balance:** round-robin kept decoders within ±1 request; no sweep point preempted.
   A host reboot changed the driver mid-session; the session was restarted on the new
   driver, and a cross-driver check showed no effect (within 1-4%).

## 5. Decisions (2026-12-19)

**Kept** (owner's selection):
1. Goodput under TTFT and inter-token-latency SLOs, from existing Phase 3 data.
2. Faster intra-node KV transfer: verify the actual transport path and bandwidth, and test
   whether reducing transport overhead changes the Phase 3 conclusions.
3. 1P3D vs aggregated DP4 for decode-heavy traffic on 4x RTX 4090 in one machine.
4. The output-equivalence investigation and repeatability checks.

**Dropped**, with reasons:
- *FP8 KV cache:* owner's decision; changes accuracy as well as bytes, which confounds the
  equivalence question.
- *Cross-node experiments and heterogeneous H100 -> L40S (old Phase 5, ~$36):* the largest
  budget item with AWS quota and setup risk; its outcome is largely predictable from the
  Phase 3 cost model; the L40S is a weak decoder (864 GB/s memory bandwidth).
- *Extensive P:D ratio sweeps (old 1P2D/2P1D/1P3D/3P1D):* on this link one prefill GPU
  already produces KV 3.5x (8B) to 5.6x (1B) faster than it can be transferred, so adding
  prefill workers cannot help. Only 1P3D on decode-heavy traffic is kept, because there the
  limit is decode capacity, not the link.
- *Intelligent routing (load-aware, prefix-affinity, conditional disaggregation, failure
  handling):* too few instances to show an effect; prefix affinity is a data-parallel question
  that vLLM's DP balancing already covers; conditional disaggregation has no prompt-length
  break-even on this link.
- *Other old optional experiments* (heterogeneous TP, H100 -> H100, 2+2 GPUs, EFA RDMA,
  deployment automation): dropped.

**Session decisions:** Phases 5 and 6 use **separate pods** (2x RTX 4090, then 4x RTX 4090).
**RTX 4090 only:** if no 4x RTX 4090 Secure Cloud pod is available for Phase 6, wait and retry
later; do not substitute another GPU type. The **1B gets full benchmark sweeps** in Phase 5.

## 6. Experiment and report plan (completed)

Order and gates: **4 -> 5 -> 6 -> 7.** Phase 4 fixes the SLO grid and writes down predictions
before any new measurement. Phase 5 selects the transport and probe settings used in Phase 6.
Each paid session needs: local implementation with tests, a mock rehearsal of the session
script, a runbook, a budget dry run, and the owner's explicit approval.

### Phase 4: Goodput under SLOs (local, $0)

**Question:** taking both latency targets into account, is there any range of TTFT and
inter-token SLOs where 1P1D beats aggregated on the Phase 3 data?

**Inputs:** the 51 Phase 3 sweep points in `runs/phase3-20261218T232403Z/<model>/<config>/sweep/<workload>/rate=<r>/bench.json`
(git-ignored locally; the archive `runs/phase3-20261218T232403Z.tar.gz` is the backup). Each
`bench.json` (written by `vllm bench serve`) holds per-request lists `ttfts`, `itls` (the
gaps of each request), `input_lens` and `output_lens`, plus `request_rate`, `duration`,
`completed`, `failed` and the metadata `topology`, `mode`, `workload`. The
configuration (`agg`, `pd_cuda`, `pd_cpu`) is the directory name; `kv_buffer_device` is in
`summary.json` (`none` for aggregated).

**Method**
- A request meets the SLO (T, G) if TTFT <= T and its token timing is within G, scored two
  ways because they differ where it matters:
  - *TPOT*: mean time per output token after the first (the mean of the request's `itls`,
    equivalently (E2E - TTFT) / (output tokens - 1)), as in vLLM's `--goodput`;
  - *worst gap*: the maximum inter-token gap of the request (captures stalls).
- SLO grids:
  - absolute: TTFT in {0.25, 0.5, 1, 2, 5} s x gap in {25, 50, 100, 200} ms;
  - scaled (DistServe-style): multiples {1.5, 2, 3, 5, 10} of each model's unloaded TTFT and
    ITL, taken from the lowest-rate aggregated point of the same workload.
- Per point and SLO: attainment (share of requests meeting it), goodput (meeting requests per
  second of benchmark duration), and per configuration the **maximum rate at 90% attainment**,
  linearly interpolated between measured rates, flagged as "not bracketed" when the crossing is
  outside the measured range.
- Both configurations use 2 GPUs, so no per-GPU normalisation is needed in Phase 4 (Phase 6
  compares 4 vs 4 GPUs).
- **Predictions for Phases 5 and 6**, written into the Phase 4 document before those sessions,
  using the capacity model "P/D capacity = min(prefill capacity x number of prefill GPUs,
  decode capacity x number of decode GPUs, link bandwidth / KV bytes per request)" calibrated on
  Phase 3. Starting points to check and refine:
  - with near-free transfer, 8B 1P1D on `prefill_heavy` is limited by one prefill GPU, about
    2.5 req/s vs 3.18 for DP2, so it still loses raw throughput; its TTFT approaches DP2's;
  - on `decode_heavy`, 1P3D reaches about 3 x 1.13 = 3.4 req/s vs about 4.1 for DP4 (~83%),
    with p99 ITL about 23 ms vs about 40 ms, so it wins goodput only for gap SLOs below about
    35 ms.

**Deliverables**
- `pdcluster-bench goodput <dirs...> --out <dir>` (new subcommand in `src/pdcluster/bench.py`,
  about 150 lines): reads `bench.json` files, writes `goodput.csv` (one row per point x SLO)
  and `max_rate.csv` (one row per configuration x workload x SLO).
- A plot command run through the CPU image, like `kv_probe plot`
  (`VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.<module> ...`): an SLO map per
  model and workload showing which mode has the higher 90%-attainment rate, and attainment vs
  request rate curves.
- Unit tests with synthetic `bench.json` files (attainment, both token criteria,
  interpolation, "not bracketed").
- `docs/phase4_goodput.md` (findings plus the written predictions) and `results/phase4/` (CSVs,
  plots).

**Pass criteria:** tests and ruff pass; every Phase 3 sweep point is scored; the predictions
are written down and committed before the Phase 5 session.

**Limitations:** the two modes' rates only partly overlap (P/D rates were capped), so some
comparisons rely on interpolation; one 60 s run per point; offline scoring, no admission
control.

### Phase 5: Intra-node transport, equivalence, repeatability (2x RTX 4090, ~$5.30)

**Questions:** what transport actually carries the KV and how fast can it go on one host? Does
removing most of the transport overhead change the Phase 3 conclusions? Why do greedy outputs
diverge? How repeatable are the measurements?

**5a. Hardware ceilings and path verification** (about 3 min)
- Record `nvidia-smi topo -m`, `nvidia-smi topo -p2p r`, and
  `torch.cuda.can_device_access_peer(0, 1)` (GeForce cards usually have peer-to-peer disabled).
- `scripts/hw_bandwidth.py` (new, runs in the image): copy bandwidth at 512 MiB, median of
  repeats, for GPU0 -> GPU1, pinned and pageable host -> GPU, and GPU -> host. This bounds every
  transport and tests whether Phase 3's 2.7 GB/s host-staging rate is a pageable-memory effect.

**5b. Transport variants** (8B and 1B; per variant an engine restart plus `kv_probe` with the
Phase 3 settings, 8 lengths x 5 repeats, about 3-4 min)

| Variant | Setting | Question |
| --- | --- | --- |
| T0 | `UCX_TLS=tcp,cuda_copy` over `eth0` (= Phase 3) | Is 400 MB/s reproducible on another pod? |
| T1 | TCP over loopback (`UCX_NET_DEVICES=lo`) | Is the container network interface the limit? |
| T2 | `UCX_TLS` unrestricted, KV staged in GPU memory | Does UCX choose `cuda_ipc`, and how fast is it? |
| T3 | KV staged in host memory, `UCX_TLS=sm,cuda_copy` | Shared memory between processes instead of TCP |

- Implement variants as topology files next to `configs/topologies/2gpu_1p1d.yaml` (or an
  env-override option in the launcher if that is cleaner); no other engine changes.
- Verification per variant: parse the `UCX_PROTO_INFO=y` lines in the engine logs into
  `transport.txt` (which transport carried the READ), check that transferred bytes match the
  model (32 or 128 KiB/token), and fit bandwidth with `pdcluster-kvprobe analyze`. A variant
  passes when the observed path equals the intended one. If UCX will not use `cuda_ipc`
  without peer-to-peer, record what it did instead; do not force it.
- Optional: NIXL/UCX thread tuning, only if vLLM 0.35 exposes it in
  `kv_connector_extra_config` (check in the image locally first, free).

**5c. Does faster transport change the conclusions?**
- With the fastest *verified* transport, rerun the 1P1D sweeps for both models on all three
  workloads at the Phase 3 rates (reuse `results/phase3/<model>/pd_cuda/plan.json`, or replan
  if capacity rises above the old cap).
- Rerun the aggregated DP2 sweeps on the same pod as the same-hardware baseline (this is also
  the cross-session repeatability check).
- Score with the Phase 4 goodput tool and compare against the written predictions.
- Order inside the session: 8B first; the 1B sweeps run last so the time budget skips them
  first if the session runs long.

**5d. Output-equivalence investigation** (both models, 32 ShareGPT prompts x 128 tokens,
greedy, seed 0)

| Control | Compares | Interpretation if outputs diverge |
| --- | --- | --- |
| C1 | aggregated on GPU0 vs aggregated on GPU1 | Divergence differs from one GPU to another |
| C2 | aggregated alone vs aggregated under background load | Compiled path is batch-composition sensitive; P/D not at fault |
| C3 | P/D with `--enforce-eager` vs an eager aggregated reference | 32/32 equal would make the cause specific to the compiled path |
| C4 | top-1 vs top-2 logprob margin at the first differing token (reference side) | Small margins confirm near-tie flips; large margins point to a KV or protocol bug, which must then be investigated |
| C5 (optional) | `VLLM_BATCH_INVARIANT=1`, if vLLM 0.35 supports it on sm_89 (check locally first) | Most direct test of batch numerics |

- Code: extend `src/pdcluster/pd_smoke.py` with a two-endpoint comparison mode (compare any two
  OpenAI endpoints, not only P/D vs reference) and logprob reporting (`logprobs: 2` on
  `/v1/completions`, report the margin at the first differing token). Background load for C2:
  run `pdcluster-bench run` (or `vllm bench serve`) concurrently from the session script. Add
  logprobs to `src/pdcluster/mock_engine.py` so tests cover the new paths.

**5e. Repeatability**
- Across sessions: T0 and the DP2/1P1D 8B points vs Phase 3 (different pod, same GPU type).
- Within the session: 3 repeats of 4 key points (8B aggregated and 1P1D on `sharegpt` at
  2.21 req/s and on `prefill_heavy` at 0.796 req/s), in separate output directories
  (`bench run` skips completed points, so repeats need their own `--out`). Report the
  coefficient of variation of throughput, TTFT p50/p99, ITL p99 and stall share; use it as the
  smallest difference the report may call real.

**Session parameters:** `pdcluster-runpod create --phase 5 --gpu "NVIDIA GeForce RTX 4090"
--count 2 --cloud SECURE --hours 3.5 --max-rate 1.85 --disk 60` (dry run first). Session time
about 2.5-2.75 h with an internal time budget (`SESSION_BUDGET_MIN`) of about 180 min; pull at
least 5 minutes before `stopAt`. Expected about 3 billed hours at $1.78/hr = **about $5.30**;
maximum at the hard stop **$6.25** (at $1.78/hr; up to $6.48 at the rate cap).

**Deliverables:** `scripts/hw_bandwidth.py`; transport topology variants; `pd_smoke`
extensions with tests; `scripts/phase5_session.sh` (reuse the Phase 3 helpers: move
`step/record/run_step/start_engines/measure/engine_info` from `scripts/phase3_session.sh` into
a shared `scripts/lib/session.sh`, or parameterise the Phase 3 script); a mock rehearsal;
`docs/phase5_runbook.md`; after the session `docs/phase5_results.md` and `results/phase5/`.

**Preparation status (2026-12-21, local, $0):** all deliverables before the session are done
(details in `docs/phase5_runbook.md`). Local checks in the vLLM 0.35 CPU image: the optional
thread tuning is exposed (`kv_connector_extra_config.num_threads`, default 4), so it runs as
optional variant T4 (8 threads, 8B only); `VLLM_BATCH_INVARIANT` is supported on sm_8x with
`FLASH_ATTN` according to the source, so C5 runs (unverified on hardware until the session).
The internal time budget defaults to 165 min rather than 180, because it is checked when a
step starts and the last step (a 1B sweep, about 14 min) can overrun it.

**Pass criteria:** every variant's transport path verified from UCX logs; all sweep points
complete with 0 failed requests; equivalence controls C1-C4 produce reports; repeat points
produce variance estimates.

**Outcome (2026-12-21, $5.09, 161 min):** all sweeps, probes, repeats and equivalence
controls (C0-C5) completed with 0 failed requests. Transport: T0, T1 and T4 verified for the
8B; T2 ran over TCP instead of `cuda_ipc`; T3's engines could not start; the 1B tables were
lost to output buffering (fixed since). T0 was selected. Results and the scored Phase 4
predictions: `docs/phase5_results.md`.

**Limitations:** same-host `cuda_ipc` or shared memory is not a cross-host network, so a fast
result here shows what the link costs, not what a multi-node deployment would get; without
peer-to-peer, `cuda_ipc` may stage through host memory.

### Phase 6: 1P3D vs aggregated DP4, decode-heavy (4x RTX 4090, ~$6-7.50)

**Question:** when decode capacity rather than the link is the limit, does giving 3 of 4 GPUs
to decode (1P3D) beat or match 4 aggregated engines (DP4) on throughput, and on goodput under
the Phase 4 SLOs?

**Method**
- New topologies: `configs/topologies/4gpu_agg_dp4.yaml` (one server, `--data-parallel-size=4`,
  `gpus: "0,1,2,3"`) and `configs/topologies/4gpu_1p3d.yaml` (prefill on GPU0, decode on GPUs
  1-3, distinct ports and NIXL side-channel ports, the existing proxy with 3 decoders).
- Transport: the fastest one verified in Phase 5, which is T0, TCP over `eth0` (decode-heavy
  moves about 32 MiB per request, so transport mainly affects TTFT and the comparison stays
  about GPU allocation). Because its speed varied between pods, the session runs one T0 KV
  probe (8B) to record the link it actually had, on the 1P3D engines right before their
  sweeps (same pod and link, no extra engine launch).
- Decode KV cache: Phase 5 saw the 8B P/D decode cache vary by 16% between launches with the
  same settings. **Checked in the vLLM 0.35 source (CPU image) and the Phase 5 logs:**
  aggregated engines size the cache after warmup (vLLM's extensible KV cache, 424 blocks =
  27,136 tokens in every 8B launch); P/D engines switch that off under NIXL ("no IMEX
  channel") and size it from a profiling estimate, which varied between cold and warm
  launches. `--kv-cache-memory-bytes` sets an exact size and disables both. Both Phase 6
  topologies set it to 3,556,769,792 bytes (424 blocks of 64 tokens, the aggregated engines'
  size in Phases 3 and 5) on every engine; `engine_info.txt` records it per engine.
- Model: 8B (the KV-memory-limited case). Workloads: `decode_heavy` primary, `sharegpt`
  secondary if the time budget allows.
- Capacity probe with about 256 requests (`PROBE_PROMPTS=256`), because Phase 3's 64-request
  probe did not saturate aggregated engines.
- Rates: 25/50/75/100% of DP4 capacity; 1P3D at the same rates, capped at 1.25x its own
  capacity as in Phase 3 (`pdcluster-bench plan --limit`). One repeated midpoint per
  configuration.
- Metrics: throughput, TTFT, ITL p50/p99, stall counts (as in Phase 3's
  `results/phase3/scripts/itl_stalls.py`), per-decoder balance (requests and KV usage per
  instance, already recorded per engine in `engine_metrics.json`), goodput with the Phase 4
  tool and SLOs, compared with the predictions written in Phase 4.
- Record the 4-GPU PCIe topology (`nvidia-smi topo -m`); pairs may cross sockets.

**Session parameters:** `pdcluster-runpod create --phase 6 --gpu "NVIDIA GeForce RTX 4090"
--count 4 --cloud SECURE --hours 2.5 --max-rate <confirmed price, about 3.9> --disk 60`. The
4x RTX 4090 price was estimated at $3.56/hr from Phase 1's per-GPU rate. The dry run reviews
the cap and estimated budget; RunPod returns the actual price on create. Session about
75-90 min. Expected about 1.75-2 billed hours =
**about $6-7.50**; maximum at the hard stop **about $9.75**. If no 4x RTX 4090 pod is
available, wait and retry later (no substitute GPU type).

**Deliverables:** the two topology files; `scripts/phase6_session.sh` (shared helpers); a mock
1P3D topology and rehearsal (`configs/topologies/mock_1p3d.yaml`); `docs/phase6_runbook.md`;
after the session `docs/phase6_results.md` and `results/phase6/`. **Done before the session:**
all of these, plus `pdcluster-bench balance` (requests, preemptions and KV usage per decode
instance and per data-parallel engine, from the recorded `engine_metrics.json`).

**Pass criteria:** both configurations healthy; every point completes with 0 failed requests;
probe saturates (requests queue at rate=inf); per-decoder balance reported.

**Limitations:** the two configurations use different balancers (vLLM's internal DP balancing
vs the proxy's round-robin), so balance is measured, not assumed; one model; 24 GB GPUs; the
prefill GPU is mostly idle on decode-heavy traffic, which is the cost being measured.

**Outcome (2026-12-21, $5.52, 41 min session):** all 27 steps passed with 0 failed requests;
all probes saturated; T0 verified (`tcp/eth0`, 335 MB/s); the KV cache pin confirmed on all 8
engines. A host reboot during the first start changed the driver (595.112.07 to .13); the
session was restarted on the new driver. 1P3D reached 67% of DP4's capacity on
`decode_heavy` and 40% on `sharegpt`, and won 5 of 180 goodput cells (DP4: 77). Results and
the scored predictions P6.1-P6.5: `docs/phase6_results.md`.

### Phase 7: Final report (local, $0)

- `docs/report.md`: the question, setup, transport-ceiling table with verified paths, KV cost
  model, goodput SLO maps, 1P3D vs DP4, predictions vs measurements, equivalence conclusion,
  repeatability bounds, limitations, and what would change with a faster cross-host link.
- README status and summary updated; this plan marked complete.

**Outcome (2026-12-21, $0):** [the technical report](report.md) consolidates the completed
experiments, including unsuccessful transport variants and limits of the hardware and
workload coverage. `results/phase7/` contains the comparative plots and their generator,
which reads the committed Phase 3, 5 and 6 data. No new GPU experiment was run.

## 7. Budget

| Item | Expected | Maximum |
| --- | --- | --- |
| Spent: Phase 1 ($0.99) + Phase 3 ($3.19) + Phase 5 ($5.09) + Phase 6 ($5.52) | $14.79 | $14.79 |
| Phase 4 (local) | $0 | $0 |
| Phase 7 (local) | $0 | $0 |
| **Total** | **$14.79** | **$14.79** |

No further paid session is planned.

Ending well under $100 is intended. Any spend not in this table needs a separate approval.

## 8. Paid session procedure (RunPod, from the WSL shell, venv active)

Follows `docs/phase3_runbook.md`; each new phase gets its own runbook with the exact commands.

```bash
cd /mnt/d/36_portfolio/disaggregated-llm-inference
read -rs RUNPOD_API_KEY && export RUNPOD_API_KEY      # owner only; never written to a file
pdcluster-runpod create --phase N --gpu "NVIDIA GeForce RTX 4090" --count K --cloud SECURE \
    --hours H --max-rate R --disk 60                  # dry run: review cap, disk, estimated hard stop
# owner approves, then the same command with --yes; prints "created <POD_ID>" and "ready: ssh ..."
POD=<POD_ID>
SSH="ssh root@<IP> -p <PORT> -i $HOME/.ssh/runpod_ed25519"
scripts/remote.sh push "$SSH"
scripts/remote.sh run  "$SSH" scripts/phaseN_session.sh   # detached; safe to disconnect
$SSH tail -f /root/pdcluster/runs/remote_run.log          # follow progress
scripts/remote.sh pull "$SSH"                             # at least 5 min before stopAt
pdcluster-runpod terminate "$POD"                         # records cost in costs/ledger.csv
pdcluster-costs summary
```

Then confirm the RunPod Pods page is empty and reconcile the ledger with the billing page. A
refused create (no capacity) costs nothing; never chain create commands with `||`. Stopping a
pod clears its container disk, so pull before the deadline whatever the session's state.

After pulling: analyse locally (`pdcluster-kvprobe analyze`, `pdcluster-bench summarize`,
plots via `scripts/vllm_cpu.sh`), copy the evidence worth committing into `results/phaseN/`
(small text, CSV, PNG; engine logs and per-point `bench.json` stay in git-ignored `runs/`),
scan it for secrets, write `docs/phaseN_results.md`, and give the owner commit commands.

## 9. Where things are

| Path | Content |
| --- | --- |
| `README.md` | Overview, component table, local setup, everyday commands |
| `docs/report.md`, `results/phase7/` | Final technical report, comparative plots and regeneration script |
| `docs/project_plan.md` | This plan |
| `docs/phase1_runbook.md`, `docs/phase1_results.md` | Phase 1 session and results |
| `docs/benchmarking.md` | Benchmark methodology and output files (Phase 2) |
| `docs/phase3_runbook.md`, `docs/phase3_results.md` | Phase 3 session and results |
| `docs/phase4_goodput.md` | Phase 4 goodput method, SLO maps and predictions for Phases 5-6 |
| `docs/phase5_runbook.md`, `docs/phase5_results.md` | Phase 5 session and results, with the Phase 4 predictions scored |
| `docs/phase6_runbook.md`, `docs/phase6_results.md` | Phase 6 session and results, with the Phase 4 predictions P6.1-P6.5 scored |
| `configs/versions.env` | Pinned image digest, versions, models |
| `configs/topologies/*.yaml` | `2gpu_1p1d` (T0) and its variants, `2gpu_agg_dp2`, `2gpu_agg_x2*`, `4gpu_agg_dp4`, `4gpu_1p3d`, `mock_1p1d`, `mock_1p3d`, `mock_agg*` |
| `configs/workloads.yaml` | `sharegpt`, `prefill_heavy`, `decode_heavy` |
| `src/pdcluster/` | `topology`, `launcher`, `bench`, `kv_probe`, `pd_smoke`, `metrics`, `mock_engine`, `costs`, `runpod`, `protocol` |
| `scripts/` | `phase1_session.sh`, `phase3_session.sh`, `phase5_session.sh`, `phase6_session.sh`, `lib/session.sh`, `hw_bandwidth.py`, `remote.sh`, `vllm_cpu.sh`, `preflight.sh`, `nixl_tcp_check.sh`, `dashboards.sh`, `auto_shutdown.sh` |
| `results/phase1/`, `results/phase3/`, `results/phase4/`, `results/phase5/`, `results/phase6/` | Committed evidence; `results/phase3/scripts/itl_stalls.py` computes stall counts, `results/phase5/scripts/` the Phase 3 vs 5 comparisons, `results/phase6/scripts/` worst gaps, decode pauses, GPU utilization and the driver check |
| `runs/` | Git-ignored raw session data, e.g. `runs/phase3-20261218T232403Z/` and its `.tar.gz` |
| `costs/ledger.csv` | Every paid session with rate, hours and cost |
