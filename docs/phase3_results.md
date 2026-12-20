# Phase 3 results: disaggregation and KV transfer cost on 2x RTX 4090

**Session:** 2026-12-18, RunPod Secure Cloud, one pod with 2x NVIDIA GeForce RTX 4090 (24 GB
each), session `phase3-20261218T232403Z`, run unattended by `scripts/phase3_session.sh`
(96 minutes).
**Outcome:** every step completed. All 36 steps passed, except the four output-equivalence
steps, which reported `MISMATCH`: every transfer succeeded, but some greedy outputs diverged
(see below). There were 65 benchmark runs (51 sweep points and 14 capacity probes), 0 failed
requests, and 160 of 160 KV probe requests transferred KV.

**Cost:** $3.19 (1.79 h at $1.78/hr), recorded in `costs/ledger.csv`. Spent to date: $4.18 of
$100.

Evidence is in [`results/phase3/`](../results/phase3/) (artifact index at the end).

## Summary

On this setup, with one host, PCIe GPUs and KV forced over UCX TCP, disaggregating 1 prefill
and 1 decode instance (1P1D) is **worse than running both GPUs as aggregated replicas** on
time to first token (TTFT) and on throughput, for both models and all three workloads. It is
**better on decode smoothness**: it removes the inter-token stalls that long prefills cause
in the aggregated engines.

- **The KV link is the bottleneck.** Transfers run at a steady 396-400 MB/s with KV staged in
  GPU memory and 595-645 MB/s staged in host memory. With GPU staging, that is about 85 ms
  per 1,024 prompt tokens for the 1B and 340 ms for the 8B. Moving the KV always takes longer
  than recomputing it here. Transfer would match recompute at about 0.8-1.8 GB/s, so there is
  no break-even prompt length up to 8,000 tokens.
- **Throughput falls with prompt length.** On the prefill-heavy workload (4,096-token prompts),
  1P1D capacity is 12-29% of aggregated, and it equals the link speed divided by KV bytes per
  request. On ShareGPT it is 63% (1B) and 72% (8B). On decode-heavy it is 56-65%, because one
  decode GPU does all the decoding and, for the 8B, its KV cache fills up.
- **Decode becomes stall-free.** With GPU-staged KV, not one of about 2.5 million
  inter-token gaps measured across 21 P/D benchmark points exceeded 50 ms. With the aggregated
  8B on the prefill-heavy workload, 23-97% of requests had at least one gap of about 210 ms.
  From 1.59 req/s up, its p99 inter-token latency (ITL) was 213-218 ms; P/D kept it at
  20-21 ms at the rates it could sustain.
- **Host-staged KV trades decode stalls for wire speed.** Staging in host memory gives a
  higher link rate and 35-52% more P/D throughput on prefill-heavy traffic. But the
  host-device copies run at about 2.7 GB/s inside the engine steps on both sides. Per-request
  TTFT is therefore the same as with GPU staging, and 33-48% of 8B decode requests see
  195-675 ms stalls.
- **Greedy outputs are not always token-identical** to the aggregated reference: 44-50% of
  32 ShareGPT prompts match. The evidence points to numerics in the compiled (CUDA graph)
  path, not corrupted KV. A control experiment is still needed; see below.

## Setup and deviations from the plan

| | Planned | Ran |
| --- | --- | --- |
| GPUs | 2x RTX A5000 (or fallback list) | 2x RTX 4090 (24 GB, sm_89), PCIe, no NVLink (`nvidia-smi topo`: `NODE`). Chosen up front after Phase 1's A5000 capacity problems; same pod type as Phase 1. |
| Engines | CUDA graphs and `torch.compile` on | as planned, including for the equivalence checks (chosen beforehand to avoid extra engine restarts). Phase 1 used `--enforce-eager`, which matters for the equivalence results. |
| KV transport | NIXL over UCX TCP | `UCX_TLS=tcp,cuda_copy`: same-host shortcuts (`cuda_ipc`, shared memory) are excluded on purpose, so the link behaves like the cross-host path planned for Phase 5. UCX reports the READ as `software emulation \| tcp/eth0`. |
| Baseline | aggregated, same 2 GPUs | one vLLM server with 2 data-parallel engines (`2gpu_agg_dp2.yaml`) |
| Router | vLLM's reference proxy | as planned (round-robin, 1P1D so no choice to make) |

Driver 595.112.07, vLLM 0.35.0, NIXL 1.5.2 (`nixl-cu13`), torch 2.14.0+cu132, FlashInfer
0.7.6.post1, host with 32 CPUs and 440 GB RAM ([`preflight.txt`](../results/phase3/preflight.txt)).

Workloads ([`configs/workloads.yaml`](../configs/workloads.yaml)): `sharegpt` (real chat
prompts, outputs end at EOS), `prefill_heavy` (4,096 random tokens in, 64 out) and
`decode_heavy` (256 in, 1,024 out), all greedy. The aggregated sweep ran at 25/50/75/100% of
its probed capacity. The P/D sweeps reused those rates, replacing any above 1.25x the P/D
capacity with the P/D capacity itself (`plan.json` per configuration). `pd_cpu` (host-staged
KV) was benchmarked on `prefill_heavy` only.

## Checks

| Step (per model) | 1B | 8B | What it shows |
| --- | --- | --- | --- |
| Preflight, datasets, downloads | PASS | PASS | Pinned stack as expected; Llama 3.1 license accepted for the token. |
| `agg`, `pd_cuda`, `pd_cpu` up | PASS | PASS | All engines and the proxy healthy, with CUDA graphs and `torch.compile`. |
| `pd_cuda/equivalence` (32 ShareGPT prompts x 128 tokens) | MISMATCH, 14/32 equal | MISMATCH, 16/32 equal | All 32 transferred KV and completed. |
| `pd_cpu/equivalence` (4 built-in prompts x 32 tokens) | MISMATCH, 3/4 | MISMATCH, 3/4 | Same prompts that matched 4/4 in Phase 1 (eager mode). |
| `pd_*/kv_probe` (8 lengths x 5 repeats) | PASS, 40/40 + 40/40 | PASS, 40/40 + 40/40 | Every request transferred KV; 1 transfer per request. |
| Probes and sweeps | PASS | PASS | Every point completed, 0 failed requests. |
| Model checks | Transformers backend, FLASH_ATTN | same | `engine_info.txt`; block size 64 inferred from bytes (below). |

## Output equivalence

Each P/D output was compared with the prefill instance serving the same request without
disaggregation (greedy, seed 0).

| | 1B | 8B |
| --- | --- | --- |
| ShareGPT x 128 tokens, GPU-staged KV | 14/32 identical | 16/32 identical |
| First differing character (non-identical ones) | 1-588, median 211 | 38-451, median 176 |
| KV probe (random prompts, 64-8,000 tokens), either staging | 36/40 identical | 29/40 identical |

The whole reference outputs are about 530-560 characters (median), so most divergences
start well into the answer.

Why this is most likely numerics, not corrupted KV:

- **Staging does not change the outcome.** In the KV probe, host-staged and GPU-staged KV
  give the *same* match/mismatch on every one of the 40 prompts, for both models. The bytes
  travel different paths (host buffer vs `cuda_copy` staging) and the same prompts diverge,
  so the divergence is deterministic and not caused by the transfer.
- **Transferred bytes are exact.** 32 KiB/token (1B) and 128 KiB/token (8B) in 64-token
  blocks, as the model shapes predict (`kv_model.txt`).
- **The divergent texts are coherent.** Inspected cases are plausible alternatives (for
  example a direct answer instead of a list of options), not garbage, which is what a flipped
  near-tie token produces and corrupted attention state does not.
- **Phase 1 matched 4/4 in eager mode** on the same four built-in prompts; with CUDA graphs
  and `torch.compile` one of them (10 tokens) diverges at character 82 (1B) and 12 (8B).

The likely mechanism: the decode instance recomputes the last prompt token itself, in a
different batch shape and kernel path from the reference's prefill, and bf16 rounding flips
near-tie tokens. **This is a hypothesis.** The control that would settle it is to compare
aggregated with aggregated under a different batch composition, and P/D in eager mode with
the same prompts. It was not run in this session.

## KV transfer cost

One request at a time, prefix caches cleared, 5 repeats per prompt length. The table is the
8B with GPU-staged KV (all four tables are in
[`kv_model.txt`](../results/phase3/kv_model.txt)):

| Prompt tokens | KV MiB | Transfer ms | Prefill ms | Aggregated TTFT ms | P/D TTFT ms |
| --- | --- | --- | --- | --- | --- |
| 64 | 8 | 21.5 | 20.9 | 23.0 | 69.3 |
| 1,024 | 128 | 340.3 | 96.1 | 96.9 | 463.4 |
| 4,096 | 512 | 1,346.9 | 400.1 | 410.8 | 1,778.3 |
| 8,000 | 1,000 | 2,673.9 | 846.3 | 855.9 | 3,554.6 |

Linear fit of transfer time against bytes (40 transfers each):

| Model, KV staging | Fit | R² | Bandwidth at which transfer = recompute |
| --- | --- | --- | --- |
| 1B, GPU | 3.4 ms + bytes / 400 MB/s | 0.995 | 1,830 MB/s |
| 1B, host | 1.6 ms + bytes / 645 MB/s | 0.998 | 1,097 MB/s |
| 8B, GPU | -1.9 ms + bytes / 396 MB/s | 0.998 | 1,239 MB/s |
| 8B, host | -3.6 ms + bytes / 595 MB/s | 0.989 | 835 MB/s |

![KV transfer and added TTFT vs prompt length](../results/phase3/kv_probe.png)

- **The rate does not depend on the model or prompt length**, only on the staging: about
  400 MB/s through GPU memory and 600-645 MB/s through host memory. Fixed overhead is a few
  milliseconds or less.
- **Disaggregation adds 3.2-3.8x the prefill time for the 8B and 4.7-5.8x for the 1B**
  (GPU staging, prompts of 1,024 tokens or more), because transfer and prefill both scale
  linearly with tokens. The 1B's KV is a quarter of the 8B's per token, but its prefill is
  about 6x faster, so the smaller model loses relatively more.
- **Host staging is faster on the wire but not end to end.** For the 8B at 8,000 tokens, it
  adds 409 ms to prefill (the GPU-to-host copy) and about 390 ms on the decode side before
  the first token (host-to-GPU). Both match about 2.6-2.7 GB/s. The added TTFT ends up the
  same as with GPU staging (2,639 vs 2,699 ms; right panel above).
- **What would make P/D pay off here:** a link of more than about 0.8-1.8 GB/s (the last
  column). Same-host `cuda_ipc`, NVLink or RDMA are far above that; TCP over this pod's
  network is not.

## Benchmarks against the aggregated baseline

### Capacity

From the capacity probes (64 requests at once, rate=inf):

| Requests/s | 1B aggregated | 1B 1P1D (GPU KV) | 1B 1P1D (host KV) | 8B aggregated | 8B 1P1D (GPU KV) | 8B 1P1D (host KV) |
| --- | --- | --- | --- | --- | --- | --- |
| sharegpt | 23.0 | 14.4 | - | 4.42 | 3.19 | - |
| prefill_heavy | 22.4 | 2.69 | 4.08 | 3.18 | 0.697 | 0.938 |
| decode_heavy | 14.2 | 9.19 | - | 2.03 | 1.13 | - |

- **Prefill-heavy P/D capacity is the link speed.** 2.69 req/s x 128 MiB (1B) and
  0.697 req/s x 512 MiB (8B) are both about 360-375 MB/s. Host staging gives about 500-550 MB/s.
- **Decode-heavy P/D capacity is one GPU's decode.** In 1P1D the prefill GPU is mostly idle
  on this workload. For the 8B, the decode instance's KV cache is the limit. It holds 28,352
  tokens, about 22 requests of 1,280 tokens, and reached 89% at 1.13 req/s.
- **Some aggregated capacities are lower bounds.** On the 1B's `sharegpt` and `decode_heavy`
  and the 8B's `sharegpt`, the aggregated probe never queued requests (64 at once was not
  enough to saturate two engines). There, the aggregated "100%" points are not saturation, and
  the true gap to P/D is at least as large as shown.

### Latency at the same offered load

The 8B, at rates both modes ran (p50 / p99, ms; [`sweeps.txt`](../results/phase3/sweeps.txt)):

| Workload, rate | Mode | TTFT | ITL | E2E p50 |
| --- | --- | --- | --- | --- |
| sharegpt, 3.32 req/s | aggregated | 56 / 130 | 17.2 / 25.9 | 2,785 |
| | 1P1D, GPU KV | 203 / 809 | 17.8 / 19.9 | 2,997 |
| prefill_heavy, 0.796 req/s | aggregated | 427 / 721 | 17.3 / 22.3 | 1,521 |
| | 1P1D, GPU KV | 6,040 / 13,615 | 18.0 / 21.0 | 7,172 |
| | 1P1D, host KV | 2,461 / 6,042 | 17.9 / 141.7 | 3,788 |
| decode_heavy, 1.02 req/s | aggregated | 70 / 84 | 17.9 / 20.7 | 18,535 |
| | 1P1D, GPU KV | 195 / 294 | 19.9 / 22.2 | 20,383 |

For the 1B the pattern is the same. On `sharegpt` at 17.3 req/s, TTFT is 16 / 29 ms
aggregated versus 75 / 278 ms P/D, with ITL p99 6.8 versus 6.4 ms. On `prefill_heavy` the
modes share no rate, because the lowest aggregated point (5.6 req/s) is twice the P/D
capacity.

At the higher aggregated rates on `prefill_heavy`, which P/D cannot sustain, the aggregated
ITL p99 jumps to 213-218 ms (8B, 1.59-3.18 req/s) and 34-45 ms (1B). At 22.4 req/s even the
1B's median ITL is 35.8 ms.

![8B p99 TTFT](../results/phase3/Llama-3.1-8B-Instruct/p99_ttft_ms.png)
![8B p99 ITL](../results/phase3/Llama-3.1-8B-Instruct/p99_itl_ms.png)

Per-model plots of p99 TTFT, p99 ITL and median end-to-end latency are in
`results/phase3/<model>/`.

### Decode stalls

p99 hides rare long gaps, so every inter-token gap in every sweep point was counted
([`itl_stalls.txt`](../results/phase3/itl_stalls.txt), produced by
[`scripts/itl_stalls.py`](../results/phase3/scripts/itl_stalls.py) from the `bench.json`
files):

| Configuration | Gaps > 50 ms | Longest gap | Requests with a gap > 100 ms |
| --- | --- | --- | --- |
| 1P1D, GPU KV, both models, all workloads (21 points) | 0 | 43 ms (8B), 39 ms (1B) | 0% |
| Aggregated 8B, `prefill_heavy` | 0.7-13.2% | 222 ms | 23-97% (rising with rate) |
| Aggregated 8B, `sharegpt` | 0.1-0.5% | 109 ms | 0-2.6% |
| Aggregated 8B, `decode_heavy`; aggregated 1B, all | ≤ 0.14% | 61 ms | 0% |
| 1P1D, host KV, 8B `prefill_heavy` | 0.5-1.0% | 675 ms | 33-48% |
| 1P1D, host KV, 1B `prefill_heavy` | 0.05-0.4% | 262 ms | 0-8% |

- **Aggregated stalls are prefill interference.** The 209-222 ms gaps are about the time of
  one 2,048-token prefill chunk of the 8B on this GPU (194 ms in the KV probe), which is what
  chunked prefill of a 4,096-token prompt inserts between decode steps. The chunk size is not
  logged, so this attribution is an inference.
- **Host-staged KV stalls the decode engine instead.** About 195 ms is the time to copy one
  512 MiB request's KV from host to GPU at the 2.7 GB/s measured above, and longer gaps are
  multiples of it (350, 530, 675 ms) when several arrive together. GPU staging does not have
  this, presumably because the KV lands directly in the decode instance's GPU cache (UCX
  stages it with `cuda_copy`), with no separate copy inside an engine step.

## Engine and memory observations

From `engine_info.txt` per configuration (engine logs stay in `runs/`):

- Both models load through vLLM's **Transformers modeling backend** (`TransformersForCausalLM`)
  with FLASH_ATTN for all attention layers. This confirms for the 8B what Phase 1 saw for the 1B.
- KV layout is `LBHNC` with the NIXL connector and `LBNHC` aggregated.
- **The 8B barely fits.** The weights take 14.96 GiB, leaving 3.46 GiB of KV cache (28,352
  tokens) for the GPU-staged P/D instances, 4.43 GiB (31,232) host-staged and 3.87 GiB
  (27,136) aggregated, at `--gpu-memory-utilization=0.85`. The 1B has 16.76 GiB (549,056
  tokens).
- **Slow transfers fill the prefill instance's cache.** The prefill instance keeps a
  request's blocks until decode has pulled them. On 8B `prefill_heavy` its KV usage was
  72-87% even at 0.35 req/s. It can hold only 6-7 requests of 4,160 tokens waiting for
  transfer.
- Engine start is about 54-56 s (cached image; `torch.compile` 10-17 s; CUDA graph capture
  about 6 s).

## Issue found and fixed

The runbook's sweep plot command (`--curve-by topology,kv_buffer_device`) silently dropped the
aggregated baseline. `pdcluster-bench` wrote `kv_buffer_device: null` for aggregated runs, and
`vllm bench sweep plot` drops rows whose curve key is null. `bench.py` now writes `"none"`.
For this session, the 30 aggregated `summary.json` files in `runs/` were relabelled the same
way (metadata only) before plotting, so `points.csv` shows `none` for those rows.

## Limits of these results

- **One host, TCP by configuration.** The numbers describe the link that Phase 5's
  cross-host setup will use, not what 1P1D on one host can do with `cuda_ipc`.
- **24 GB GPUs constrain the 8B.** The KV cache holds 27-31k tokens per GPU, which caps batch
  size in both modes. Larger GPUs would change the decode-heavy comparison.
- **Short points.** Each sweep point is about 60 s of arrivals, one run per point, so there
  are no confidence intervals. Neighbouring rates agree well, but small differences (for
  example ITL p50 within 1 ms) should not be read as real.
- **1P1D only.** The prefill:decode ratio was not tuned, and the router has no choices to make.
  Both are Phase 4 questions.

## Operational lessons

- **Bring-up was fast this time.** It took about 6 minutes from create to SSH ready (20-25 in
  Phase 1), and the 96-minute session ran unattended within its 150-minute budget, so the
  pod was billed for 1.79 h of its 3.25 h hard stop.
- **Resumable, time-boxed scripts worked.** Nothing needed to be rerun or debugged on the pod.
- **The plotting key bug was only visible with real data**, because the mock rehearsal never
  compared aggregated and P/D curves in one plot. Future rehearsals should plot what the
  session will plot.
- **Docker Desktop on Windows** stopped responding once during the local analysis and needed
  a restart. It is only used locally for vLLM's CPU image.

## Artifact index (`results/phase3/`)

| File | Content |
| --- | --- |
| `summary.txt` | Pass/fail and duration per step |
| `session.log` | Full console output of `scripts/phase3_session.sh` |
| `preflight.txt` | Host, GPU, driver, topology and package versions |
| `gpu.csv` | Utilization, memory and power per GPU every 5 s |
| `kv_probe.csv`, `kv_model.txt`, `kv_model.json`, `kv_probe.png` | KV probe per prompt length, transfer fits, plot |
| `sweeps.txt` | Every sweep point, all configurations, one table |
| `itl_stalls.txt`, `scripts/itl_stalls.py` | Inter-token gap counts per point and the script that produced them |
| `<model>/points.csv` | Every benchmark point (sweeps and probes) with engine and NIXL metrics (`pdcluster-bench summarize`) |
| `<model>/*.png` | p99 TTFT, p99 ITL and median E2E against request rate, per workload |
| `<model>/{agg,pd_cuda,pd_cpu}/` | `plan.json` (capacities, chosen rates), `commands.txt` (exact `vllm serve` commands), `engine_info.txt`; P/D also `equivalence.json` and `kv_probe.json` |

Per-point `bench.json` files (per-request latencies), engine logs and Prometheus dumps stay in
`runs/phase3-20261218T232403Z/` (git-ignored, 176 MB; archive
`runs/phase3-20261218T232403Z.tar.gz`).
