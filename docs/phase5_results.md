# Phase 5 results: intra-node transport, faster KV transfer, equivalence, repeatability

**Session:** 2026-12-21, RunPod Secure Cloud, one pod with 2x NVIDIA GeForce RTX 4090 (24 GB
each), session `phase5-20261221T074435Z`, run unattended by `scripts/phase5_session.sh`
(161 minutes, inside the 165-minute budget; no step skipped).
**Outcome:** 67 steps. Every benchmark, probe and sweep passed with 0 failed requests. T3
(shared memory) never started; T2 did not get the transport it asked for; the 1B
transport paths could not be verified from the logs (all explained below). The equivalence
reports are complete.
**Cost:** $5.09 (2.86 h at $1.78/hr), recorded in `costs/ledger.csv`. Spent to date: $9.27 of
$100.

Evidence is in [`results/phase5/`](../results/phase5/) (artifact index at the end).

## Summary

- **No faster intra-node transport was available.** Without GPU peer-to-peer access, UCX
  picked TCP even when every transport was allowed (T2), and shared memory (T3) could not
  start under NIXL. TCP over `eth0` (T0, the Phase 3 setting) stays the transport for
  Phase 6.
- **The same TCP path ran 74-75% faster than in Phase 3: 689 MB/s (8B) and 700 MB/s (1B),
  against 396 and 400 MB/s.** Same GPU type, same software and settings, different host. The
  GPUs do the same work at the same speed: the 8B aggregated baseline reproduces Phase 3
  within 1% on throughput and 7% on TTFT p50. **Hypothesis:** UCX emulates the KV read over
  TCP on the CPU, and this pod's CPU (desktop Ryzen 9 7950X, up to 5.9 GHz) is faster per
  core than Phase 3's server host (not recorded). The 1B aggregated TTFT, which is mostly CPU
  overhead on short prompts, is also 16-24% lower on ShareGPT and decode-heavy (8-12% on
  `prefill_heavy`, where GPU time dominates).
- **So Phase 5 measured the Phase 4 question at a 1.74x faster link, as intended.** P/D
  improved where the link was the limit, and did not where GPU allocation was:
  - `prefill_heavy` P/D capacity rose 54% (8B) and 75% (1B), as the Phase 4 capacity model
    predicts for the new link speed (within 9% and 2%). 8B TTFT p50 at 0.796 req/s fell from
    6.0 s to 1.7 s (aggregated: 0.42 s).
  - ShareGPT and decode-heavy P/D TTFT p50 fell by about the shorter transfer time:
    163-203 ms to 120-145 ms (8B ShareGPT). Aggregated is still at 49-56 ms.
  - On TPOT, **P/D still wins no SLO cell.** Aggregated still sustains 2-3x the
    `prefill_heavy` rate and more on decode-heavy.
- **Goodput: P/D's SLO wins grew from 20 to 37 of 540 cells, all on the worst-gap
  criterion.** The new wins are 8B `prefill_heavy` at TTFT ≤ 4-5 s (none in Phase 4),
  decode-heavy at gap ≤ 25 ms up to 1.39 req/s (0.56 in Phase 4) and the first 1B wins.
  Running P/D at higher rates also made its capacity limit visible: 12 decode-heavy cells
  at gaps of 50 ms and above turned from undetermined into aggregated wins.
- **A second difference from Phase 3: the 8B P/D decode instance had 16% more KV cache**
  (32,896 against 28,352 tokens). This explains most of the 21% higher 8B decode-heavy
  P/D capacity. Above it (1.52 req/s), vLLM preempted requests and gaps reached 1.9 s.
- **Equivalence (closed):** the greedy divergences are batch-dependent numerics, not P/D or
  KV transfer. They occur between two aggregated engines too, at the first differing token
  the top-2 margin is at most 0.188 nats, and batch-invariant mode makes both controls
  identical (32/32). By the owner's decision, equivalence and repeatability are finished
  topics.
- **Repeatability:** 3 extra runs of 4 points. Coefficients of variation are 0-3% for
  throughput, TTFT p50 and ITL p99, and up to 11% for aggregated TTFT p99 on `prefill_heavy`.
  Differences larger than about 5% (p50) or 15% (aggregated p99) are real.

## Setup and differences from Phase 3

| | Phase 3 (2026-12-18) | Phase 5 (2026-12-21) |
| --- | --- | --- |
| GPUs | 2x RTX 4090, PCIe, `NODE` (separate PCIe host bridges) | 2x RTX 4090, PCIe, `PHB` (one host bridge) |
| Host | 32 CPUs visible, 440 GB RAM, model not recorded | AMD Ryzen 9 7950X (16 cores, 32 threads, up to 5.9 GHz), 124 GB RAM, 1 NUMA node ([`host_cpu.txt`](../results/phase5/host_cpu.txt)) |
| Driver | 595.112.07 | 595.112.13 |
| Software | vLLM 0.35.0, NIXL 1.5.2, torch 2.14.0+cu132, FlashInfer 0.7.6.post1 | same image and versions |
| Settings | `--gpu-memory-utilization=0.85`, CUDA graphs and `torch.compile` | same topologies (`2gpu_agg_dp2`, `2gpu_1p1d`) |
| 8B P/D decode KV cache | 28,352 tokens (3.46 GiB) | 32,896 tokens (4.02 GiB); aggregated unchanged at 27,136 per engine |

Workloads, sweep length (60 s of arrivals per point) and the aggregated rates are those of
Phase 3. The aggregated sweeps reused Phase 3's capacities (`plan.json`); the P/D sweeps
planned from their own probe and Phase 3's capacities, as in Phase 3.

**The KV cache difference (hypothesis).** For the 8B, every first P/D launch of a session
compiled from a cold cache (10-17 s) and got 3.46 GiB of KV cache: Phase 3 `pd_cuda`,
Phase 5 T0. Every later P/D launch, on the warm cache (6 s compilation), got 4.02 GiB: T1, T2,
T4, `pd_T0`, C0. Aggregated launches got 3.87 GiB, cold or warm. Phase 3's P/D sweeps
therefore ran with the smaller cache, Phase 5's with the larger. vLLM sizes the cache from
the memory it measures during startup, so whatever compilation leaves allocated would reduce
it. That mechanism is a guess; the correlation is 7 of 7 launches.

## 5a. Hardware ceilings

From [`hw/hw_bandwidth.txt`](../results/phase5/hw/hw_bandwidth.txt) and
[`hw/topology.txt`](../results/phase5/hw/topology.txt):

| Copy (512 MiB, median of 5) | GB/s |
| --- | --- |
| GPU0 -> GPU1, GPU1 -> GPU0 | 12.0, 11.9 |
| host -> GPU, pinned | 13.4 |
| GPU -> host, pinned | 13.2 |
| host -> GPU, pageable | 13.1 |
| GPU -> host, pageable | 12.9 |

- **Peer-to-peer access is off** (`can_device_access_peer` False both ways; `topo -p2p r`
  reports `CNS`, chipset not supported). GPU-to-GPU copies go through host memory at about
  12 GB/s.
- **Every link on the box is 17x faster than the KV transfer.** The ceiling is not PCIe.
  The KV path is limited by how UCX moves the bytes (CPU-emulated reads over TCP), not by
  the hardware.
- **Pinned and pageable host copies are within 3%.** Phase 3's 2.7 GB/s host-staging rate
  was not a pageable-memory effect at the copy level. It was measured inside engine steps
  on another host, so this does not fully explain it either.

## 5b. Transport variants

Each variant restarted the 1P1D engines and ran the Phase 3 KV probe (8 prompt lengths x 5
repeats, one request at a time). `transport.txt` lists the protocol UCX reported for the KV
READ ([`transport.txt`](../results/phase5/transport.txt)).

| Variant | Setting | UCX's READ path | Verified | 8B fit | 1B fit |
| --- | --- | --- | --- | --- | --- |
| T0 | `UCX_TLS=tcp,cuda_copy` over `eth0` (= Phase 3) | software emulation, `tcp/eth0` | 8B yes, 1B no tables | 689 MB/s | 700 MB/s |
| T1 | T0 with `UCX_NET_DEVICES=lo` | software emulation, `tcp/lo` | 8B yes, 1B no tables | 686 MB/s | 650 MB/s |
| T2 | `UCX_TLS=all` | software emulation, `tcp/eth0` (wanted `cuda_ipc`) | no: wrong path | 691 MB/s | 685 MB/s |
| T3 | KV in host memory, `UCX_TLS=sm,cuda_copy` | engines did not start | no | - | - |
| T4 | T0 with `num_threads: 8` (default 4), 8B only | software emulation, `tcp/eth0` | yes | 664 MB/s | - |

All fits have R² ≥ 0.998 over 40 transfers. Bytes per token were exactly as the model
shapes predict (128 KiB for the 8B, 32 KiB for the 1B).

- **TCP is the only path UCX uses here.** Loopback (T1) is no faster than `eth0`, so the
  container network is not the limit. With every transport allowed (T2), UCX still chose
  TCP, presumably because without peer-to-peer access `cuda_ipc` cannot reach the other
  GPU. As the plan required, this was recorded, not forced.
- **More NIXL threads do not help** (T4: 664 against 689 MB/s, 4% slower), presumably
  because each transfer is a single request that one thread serves.
- **T3 cannot work as configured.** UCX needs a transport that supports active messages to
  create NIXL's endpoints. Shared memory has no peer failure handler and `cuda_copy` has no
  active messages, so endpoint creation failed ("Destination is unreachable") and the engine
  exited 32 s after starting ([`transport/T3/failure.txt`](../results/phase5/Llama-3.1-8B-Instruct/transport/T3/failure.txt)).
  Adding `tcp` to `UCX_TLS` would let it start. Whether UCX would then move the data over
  shared memory or over TCP is untested. T3 is not needed for Phase 6.
- **T0 was selected** as the fastest verified variant. T2's 691 MB/s is the same path
  within noise.
- **Why the 1B tables are missing:** UCX prints its protocol tables through C stdio, which
  buffers output written to a file. The 1B T0 log ends mid-line at `[17978`, followed by
  Python's log lines. The rest of the table was still in the buffer when the engine stopped,
  and was lost. The 8B logs have complete tables only because later connections flushed
  them. The 1B transfers ran at the same 650-700 MB/s, and the 1B `pd_T0` sweep log shows the
  same `tcp/eth0` READ table, so the path is the same. The launcher now starts engines with
  line-buffered output (`stdbuf -oL -eL`).

### KV transfer cost at 689 MB/s

8B, T0 ([`kv_model.txt`](../results/phase5/kv_model.txt) has every variant and model):

| Prompt tokens | KV MiB | Transfer ms | Prefill ms | Aggregated TTFT ms | P/D TTFT ms | Phase 3 P/D TTFT ms |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 8 | 12.6 | 19.7 | 20.8 | 55.4 | 69.3 |
| 1,024 | 128 | 190.8 | 95.1 | 95.2 | 310.0 | 463.4 |
| 4,096 | 512 | 780.4 | 401.5 | 402.0 | 1,206.4 | 1,778.3 |
| 8,000 | 1,000 | 1,529.7 | 851.4 | 855.5 | 2,405.9 | 3,554.6 |

- Prefill time is the same as in Phase 3 (400 ms at 4,096 tokens, against 400.1). Only the
  transfer changed.
- **Still no break-even.** Transfer takes longer than recomputing at every length. It would
  match recompute at 1.23 GB/s (8B) and 1.83 GB/s (1B), the same thresholds as Phase 3,
  because the GPU compute did not change. At 689 MB/s, P/D adds 2.0-2.3x the prefill time
  for the 8B, against 3.2-3.8x in Phase 3.

## 5c. Does faster transport change the conclusions?

### Capacity

P/D capacity probes (64 requests at once, rate=inf):

| Requests/s | Phase 3 P/D | Phase 5 P/D | Change | What limits it |
| --- | --- | --- | --- | --- |
| 8B `prefill_heavy` | 0.697 | 1.072 | +54% | the link (model: 0.92 x 689 MB/s / 537 MB = 1.18) |
| 1B `prefill_heavy` | 2.69 | 4.71 | +75% | the link (model: 4.81) |
| 8B `decode_heavy` | 1.13 | 1.37 | +21% | decode KV cache (+16% tokens) |
| 8B `sharegpt` | 3.19 | 3.60 | +13% | decode GPU; the probe is a lower bound |
| 1B `decode_heavy` | 9.19 | 10.22 | +11% | not the KV cache (3-13% full in Phase 3); per-transfer overhead or the CPU |
| 1B `sharegpt` | 14.4 | 17.1 | +19% | same as above |

Aggregated capacities (Phase 3, reused): 8B 3.18 / 2.03 / 4.42 and 1B 22.4 / 14.2 / 23.0 req/s
(`prefill_heavy` / `decode_heavy` / `sharegpt`). P/D's share of aggregated capacity on
`prefill_heavy` rose from 22% to 34% (8B) and from 12% to 21% (1B). **P/D still loses raw
throughput everywhere.**

### Latency at the same offered load

The 8B, p50 / p99 in ms ([`sweeps.txt`](../results/phase5/sweeps.txt)):

| Workload, rate | Mode | TTFT | ITL | E2E p50 |
| --- | --- | --- | --- | --- |
| `sharegpt`, 3.32 req/s | aggregated | 56 / 120 | 17.2 / 26.9 | 2,826 |
| | 1P1D, Phase 5 | 134 / 411 | 17.8 / 19.4 | 2,910 |
| | 1P1D, Phase 3 | 203 / 809 | 17.8 / 19.9 | 2,997 |
| `prefill_heavy`, 0.796 req/s | aggregated | 422 / 967 | 17.3 / 20.4 | 1,515 |
| | 1P1D, Phase 5 | 1,669 / 4,324 | 18.0 / 19.4 | 2,782 |
| | 1P1D, Phase 3 | 6,040 / 13,615 | 18.0 / 21.0 | 7,172 |
| `decode_heavy`, 1.02 req/s | aggregated | 69 / 80 | 17.9 / 18.8 | 18,534 |
| | 1P1D, Phase 5 | 143 / 199 | 20.0 / 21.6 | 20,394 |
| | 1P1D, Phase 3 | 195 / 294 | 19.9 / 22.2 | 20,383 |

For the 1B, on `sharegpt` at 17.3 req/s, TTFT is 12.5 / 22.5 ms aggregated against 35 / 123 ms
P/D (Phase 3 P/D: 75 / 278), with ITL p99 5.3 against 4.6 ms.

- **The aggregated baseline reproduces Phase 3** (8B: same throughput, TTFT p50 within 7%,
  ITL p50 identical). The P/D changes are therefore not a general speed-up of the new pod's
  GPUs.
- **P/D TTFT dropped by about the shorter transfer.** At the rates both sessions ran, the 8B
  ShareGPT transfer under load took 70-74 ms per request (127-161 ms in Phase 3), and TTFT p50
  fell by 44-70 ms. The remaining
  gap to aggregated (about 80 ms) is the transfer plus the extra proxy hop and decode-side
  request.
- **P/D's decode is still free of stalls up to its capacity.** The aggregated 8B still has
  about 210 ms gaps on `prefill_heavy` (21-97% of requests, by rate). P/D had no gap above
  50 ms on 8B `prefill_heavy` or `sharegpt` and no 1B gap above 33 ms
  ([`itl_stalls.txt`](../results/phase5/itl_stalls.txt)). One exception: at 1.07 req/s on
  `prefill_heavy` (at capacity), 1 of 64 requests (1.6%) had a 124 ms gap.
- **Past the decode KV cache, P/D breaks abruptly.** At 1.52 req/s on 8B decode-heavy, the
  decode cache reached 100% and vLLM preempted 27 requests (decode log, 09:12:39-49). Its
  TTFT p99 jumped to 1.35 s and its worst gaps to 1.9 s, with 52% of requests stalled. At
  1.36 req/s it had no gap above 25 ms. Aggregated decode degrades gradually instead (worst
  gaps 43-65 ms at its capacity).

### Worst gaps, the metric P/D wins on

Each request's single largest inter-token gap, 8B, from the `bench.json` files
([`scripts/worst_gaps.py`](../results/phase5/scripts/worst_gaps.py)):

| Point | Aggregated, p50 / p90 (ms) | 1P1D Phase 3, p50 / p90 | 1P1D Phase 5, p50 / p90 |
| --- | --- | --- | --- |
| `decode_heavy` 0.508 req/s | 37.7 / 38.0 | 23.9 / 24.3 | 20.7 / 21.1 |
| `decode_heavy` 1.02 req/s | 38.9 / 39.3 | 26.3 / 27.2 | 22.5 / 24.4 |
| `sharegpt` 3.32 req/s | 47.6 / 83.1 | 21.1 / 23.7 | 19.0 / 19.8 |

- Aggregated worst gaps are unchanged from Phase 3 (37-43 ms on decode-heavy). They come
  from prefills of new requests sharing a step with running decodes.
- **P/D's worst gaps fell by 2-4 ms.** At decode-heavy 1.02 req/s that moves the whole
  distribution under 25 ms: 100% of requests now meet a 25 ms worst-gap SLO, against 0% in
  Phase 3. The ITL p99 barely changed (21.6 against 22.2 ms), so this is a shift of each
  request's single largest gap, and a 25 ms threshold is sensitive to it. **Hypothesis:** the
  decode engine's step is briefly delayed while a KV transfer completes (UCX progress and
  block registration run on the CPU), and a shorter transfer or a faster CPU shortens the
  delay. The data cannot separate the two.

### Goodput under the Phase 4 SLOs

Same tool, SLO grid and 90% attainment target as Phase 4
([`goodput.txt`](../results/phase5/goodput/goodput.txt)). Phase 4's maps are on the left,
Phase 5's on the right. Blue means aggregated, orange P/D (GPU-staged KV over TCP), grey
undetermined, white none.

| Phase 4 (Phase 3 data, 396 MB/s) | Phase 5 (689 MB/s) |
| --- | --- |
| ![Phase 4, 8B absolute](../results/phase4/slo_map_Llama-3.1-8B-Instruct_absolute.png) | ![Phase 5, 8B absolute](../results/phase5/goodput/slo_map_Llama-3.1-8B-Instruct_absolute.png) |

The other maps: Phase 5
[8B scaled](../results/phase5/goodput/slo_map_Llama-3.1-8B-Instruct_scaled.png),
[1B absolute](../results/phase5/goodput/slo_map_Llama-3.2-1B-Instruct_absolute.png),
[1B scaled](../results/phase5/goodput/slo_map_Llama-3.2-1B-Instruct_scaled.png) and
[8B attainment curves](../results/phase5/goodput/attainment_Llama-3.1-8B-Instruct.png).

Cells where P/D is certainly best, out of 540 (2 models x 3 workloads x 45 SLOs x 2
criteria; [`scripts/compare_phase4.py`](../results/phase5/scripts/compare_phase4.py)):

| | Phase 4 | Phase 5 | What changed |
| --- | --- | --- | --- |
| 8B `decode_heavy`, worst gap | 9 | 11 | 2 more scaled cells; the 25 ms row's P/D rate rose from 0.56 to 1.39 req/s |
| 8B `prefill_heavy`, worst gap | 0 | 9 | new: TTFT ≤ 5 s (absolute) and ≤ 4.2 s (scaled), P/D at 0.85-0.89 req/s, aggregated below 0.796 |
| 8B `sharegpt`, worst gap | 11 | 11 | unchanged; still not at TTFT ≤ 250 ms |
| 1B, worst gap | 0 | 6 | new: scaled TTFT ≤ 74-149 ms with gap ≤ 7-10 ms (decode-heavy), and 2 ShareGPT cells |
| Any TPOT cell | 0 | 0 | P/D wins none |
| **Total** | **20** | **37** | |

Other changes:
- **Aggregated took 12 absolute (gap ≥ 50 ms) and 6 scaled 8B decode-heavy worst-gap cells**
  that were undetermined, and 5 scaled TPOT cells. P/D now ran up to 1.52 req/s and failed there (preemption), so the
  map shows its capacity limit (about 1.4 req/s) below aggregated's 2.03.
- **Tight-TTFT cells P/D used to lose became ties:** 8B ShareGPT TPOT at TTFT ≤ 500 ms
  (4 cells, both ≥ 4.42 req/s). At TTFT ≤ 250 ms aggregated still wins: P/D's TTFT p90 is
  above 250 ms at every rate. Even at 2.21 req/s only 83% of its requests meet it (60% in
  Phase 3).
- At the same offered load, attainment changed only for P/D:

| 8B, rate, SLO | Aggregated (TPOT / worst gap) | P/D Phase 3 | P/D Phase 5 |
| --- | --- | --- | --- |
| `sharegpt` 3.32, TTFT ≤ 0.25 s, gap ≤ 100 ms | 100% / 100% | 62% / 62% | 84% / 84% |
| `decode_heavy` 1.02, TTFT ≤ 1 s, gap ≤ 25 ms | 100% / 3% | 100% / 0% | 100% / 100% |
| `prefill_heavy` 0.796, TTFT ≤ 5 s, gap ≤ 200 ms | 100% / 79% | 31% / 31% | 100% / 100% |
| `prefill_heavy` 0.796, TTFT ≤ 2 s, gap ≤ 200 ms | 100% / 79% | 4% / 4% | 62% / 62% |

**Answer to the Phase 4 question "transport or GPU allocation?":** both, separated as Phase 4
predicted. A 1.74x faster link removed most of P/D's TTFT and `prefill_heavy` losses in
proportion to the transfer time. It changed nothing on TPOT or on decode-bound capacity,
which one decode GPU sets. P/D's goodput advantage remains decode isolation (worst gap), and
it now holds at higher rates and looser TTFT limits.

## Predictions from Phase 4, scored

The predictions were written before this session (`docs/phase4_goodput.md`). B is the
verified link speed, which turned out to be 0.69 GB/s instead of the several GB/s several
predictions assumed.

| Prediction | Outcome |
| --- | --- |
| **P5.1** T0 reproduces 396-400 MB/s within ±5%; 8B P/D `prefill_heavy` capacity 0.70 ±10% | **Wrong.** 689-700 MB/s and 1.07 req/s. The GPU-bound aggregated baseline did reproduce. Cross-session KV speed depends on the host. |
| **P5.2** P/D `prefill_heavy` capacity ≈ min(prefill, 0.92 B / KV bytes); still loses raw throughput | **Confirmed** at B = 0.69 GB/s: predicted 1.18 (8B) and 4.81 (1B), measured 1.07 and 4.71 (-9%, -2%). Still 34% and 21% of aggregated. The prefill-bound regime (B > 1.5-2.2 GB/s) was not reached. |
| **P5.3** `prefill_heavy` TTFT ≈ prefill + bytes / B + one prefill queue; approaches aggregated but stays above | **Direction confirmed; numbers not tested** (they were for 3 and 10 GB/s). At 0.69 GB/s: 0.40 + 0.78 = 1.18 s before queueing; measured p50 1.67 s, aggregated 0.42 s. |
| **P5.4** 8B decode-bound capacity changes < 10%; TTFT p50 drops by the transfer time; open question whether 1B capacity rises | **Mixed.** TTFT: confirmed (8B ShareGPT -44 to -70 ms for -56 to -86 ms of transfer). 8B capacity: +21% decode-heavy and +13% ShareGPT, mostly from the larger decode KV cache, a confound the prediction did not foresee. 1B: rose 11-19%, so something besides the KV cache limits it. |
| **P5.5** Goodput: P/D wins no TPOT cell; keeps its worst-gap wins; ShareGPT wins extend to TTFT ≤ 250 ms; 8B `prefill_heavy` becomes P/D wins at TTFT ≥ 1 s (90% rate 1.0-1.2 req/s); tight-TTFT losses become ties | **Mostly confirmed.** No TPOT win, worst-gap wins kept, 8B `prefill_heavy` turned to P/D. But only at TTFT ≥ 4-5 s and 0.85-0.89 req/s, as expected for the slower-than-assumed link. ShareGPT did not extend to 250 ms. Ties appeared at 500 ms, not 250 ms. 1B `prefill_heavy` did not turn: P/D's capacity (4.7) is below aggregated's lowest rate (5.6). |
| **P5.6** Host-staged KV over shared memory (T3) keeps the decode stalls | **Not testable:** T3 engines could not start (see 5b). |

## 5d. Output equivalence (closed)

32 ShareGPT prompts x 128 tokens, greedy, seed 0, top-2 logprobs
([`equivalence.txt`](../results/phase5/equivalence.txt); reports without logprobs in
`results/phase5/<model>/equivalence/`):

| Control | Compares | 8B identical | 1B identical |
| --- | --- | --- | --- |
| C0 | P/D (compiled) vs reference | 17/32 | 14/32 |
| C1 | aggregated GPU0 vs GPU1 | 20/32 | 32/32 |
| C2 | aggregated idle vs under load | 16/32 | 17/32 |
| C3 | P/D eager vs eager reference | 14/32 | 19/32 |
| C4 | top-1 minus top-2 margin at the first differing token | max 0.125 nats | max 0.188 nats |
| C5 | C1 and C2 with `VLLM_BATCH_INVARIANT=1` | 32/32, 32/32 | 32/32, 32/32 |

- **The divergence is not caused by P/D or the KV transfer.** Two aggregated engines diverge
  just as often (C1 8B, C2 both models) without any transfer. Eager mode does not remove it
  (C3), so it is not specific to the compiled path, as Phase 3 had guessed.
- **It is near-tie flips:** at the first differing token, the margin is at most 0.188 nats,
  and the other side chose the reference's second choice in 102 of 107 divergences.
- **Batch composition is the cause.** With batch-invariant kernels, the C1 and C2 comparisons
  become identical for both models. C1 on the 8B also diverged between two GPUs of the same
  type, presumably because each engine saw different batch shapes over time.
- The owner closed this topic: no further equivalence work is planned.

## 5e. Repeatability

Three extra runs of each of 4 points (8B, `sharegpt` 2.21 req/s and `prefill_heavy` 0.796
req/s, both modes), so 4 runs per point, as coefficients of variation:

| Point | req/s | TTFT p50 | TTFT p99 | ITL p99 | Stall share |
| --- | --- | --- | --- | --- | --- |
| aggregated `prefill_heavy` | 0.2% | 0.1% | 11.2% | 4.9% | 8.2% |
| aggregated `sharegpt` | 0.1% | 1.7% | 3.4% | 0.6% | - |
| 1P1D `prefill_heavy` | 0.0% | 0.7% | 0.4% | 0.4% | - |
| 1P1D `sharegpt` | 0.0% | 2.8% | 1.6% | 0.2% | - |

- **Within a session, the measurements are tight.** Medians vary by under 3%. The aggregated
  `prefill_heavy` tail (TTFT p99, stall share) varies by 8-11%, because a few long prefill
  chunks decide it.
- **Across sessions,** GPU-bound numbers reproduce (8B aggregated throughput within 1%, TTFT
  p50 within 7%, ITL identical). The KV transfer speed did not (+74%), nor did the P/D decode
  KV cache size (+16%). Both depend on things outside the experiment's settings: the host
  CPU, and the compile cache state at launch.
- The owner closed this topic: Phase 6 keeps its planned single repeated midpoint per
  configuration and no further repeatability work.

## What this changes for Phase 6

- **Transport:** T0 (TCP over `eth0`), as planned. Its speed depends on the pod, so Phase 6
  should run one T0 KV probe at the start to record the link it actually had.
- **Pin the decode KV cache size.** 1P3D capacity on decode-heavy is about 3 x one decoder's
  KV-cache-bound rate. A 16% swing between launches would decide the comparison with DP4. The
  topologies should fix it explicitly (for example vLLM's KV cache memory setting, to be
  checked in the CPU image) instead of relying on the memory profile at launch.
- **The Phase 4 predictions P6.1-P6.3 assumed 28,352 tokens and 400 MB/s.** With 32,896 tokens,
  the 1P3D capacity estimate becomes about 3 x 1.25-1.37 = 3.7-4.1 req/s, close to DP4's
  about 4.1. With about 690 MB/s, 1P3D TTFT p50 would be about 140-155 ms rather than
  190-200 ms. These are adjustments to hypotheses, not results. The original predictions
  stay as written, for scoring.
- Record the host CPU (`scripts/preflight.sh` now does).

## Limits of these results

- **No fast transport was tested.** On GeForce cards without peer-to-peer, no variant got
  past TCP. What P/D does with `cuda_ipc`, NVLink or RDMA (several GB/s and up) remains a
  prediction (P5.2, P5.3).
- **Two changes at once.** The link speed and the decode KV cache both changed from Phase 3.
  The link explains `prefill_heavy` and TTFT. The cache explains most of the 8B decode-heavy
  capacity change. The worst-gap shift has no clear attribution.
- **The CPU explanation for the faster link is a hypothesis.** Phase 3's CPU model was not
  recorded, and no session varied the CPU on purpose.
- **Short points, one run each** (except the 4 repeated points). The repeats show medians are
  stable within 3%, but tail metrics of single points carry about 10%.

## Operational lessons

- **The 165-minute budget fit:** 161 minutes, pulled before the 3.5 h stop, 2.86 h billed
  ($5.09; estimated about $5.30).
- **A dead engine cost 20 minutes per T3 launch.** The T3 engines exited after 32 s, but the
  launcher only polled `/health` until its 1,200 s timeout (2 x 20 min). `pdcluster-launch
  wait --run-dir` now fails as soon as a started process exits. The session helper passes it.
- **Buffered C output lost evidence.** The UCX tables were cut off in some logs (see 5b).
  Engines now run with line-buffered stdout and stderr.
- **The host was not recorded in Phase 3**, which left the main cross-session difference
  unexplained. `scripts/preflight.sh` now records the CPU model, cores and clock.
- **Docker Desktop on Windows hung twice during local work** (once before the session, once
  during plotting). A restart fixed it each time. Free Windows memory was 3-4 GB of 15.6 GB.

## Artifact index (`results/phase5/`)

| File | Content |
| --- | --- |
| `summary.txt` | Pass/fail and duration per step |
| `session.log` | Full console output of `scripts/phase5_session.sh` |
| `preflight.txt`, `host_cpu.txt` | Host, GPU, driver, topology and package versions; `lscpu` of the pod |
| `hw/` | `hw_bandwidth.txt` / `.json` (copy bandwidth, peer access), `topology.txt` (`nvidia-smi topo -m`, `-p2p r`) |
| `gpu.csv` | Utilization, memory and power per GPU every 5 s |
| `transport.txt` | Per variant: expected and observed UCX READ path, bytes/token check, transfer fit |
| `kv_model.txt`, `kv_model.json`, `kv_probe.csv` | KV probe per prompt length and transfer fits, every variant and model |
| `kv_probe_variants_<model>.png` | Transfer time and added TTFT against prompt length, one curve per variant |
| `sweeps.txt` | Every sweep point, both configurations, both models |
| `itl_stalls.txt` | Inter-token gap counts per sweep point (`scripts/itl_stalls.py`, from Phase 3) |
| `goodput/` | `goodput.txt`, `goodput.csv`, `max_rate.csv`, SLO maps and attainment plots (Phase 4 tool) |
| `equivalence.txt` | Match counts and logprob margins for C0-C5 |
| `scripts/` | `itl_stalls.py`, `worst_gaps.py` (per-request worst gap, Phase 3 vs 5), `compare_phase4.py` (verdict changes, same-rate attainment), `probe_capacity.py` (probe throughputs) |
| `<model>/points.csv` | Every sweep and P/D probe point with engine and NIXL metrics (`pdcluster-bench summarize`; repeats excluded) |
| `<model>/*.png` | p99 TTFT, p99 ITL and median E2E against request rate, per workload |
| `<model>/{agg,pd_T0}/` | `plan.json`, `commands.txt`, `engine_info.txt`; 8B also `repeats.txt` / `.csv` |
| `<model>/transport/T*/` | `commands.txt`, `engine_info.txt`, `kv_probe.json`, `transport.txt` / `.json`; T3 `failure.txt` (the UCX error) |
| `<model>/equivalence/` | C0-C5 reports without per-token logprobs; `commands.txt` and `engine_info.txt` per engine set |

Per-point `bench.json` files, engine logs (with the UCX tables), Prometheus dumps and the full
equivalence reports with logprobs stay in `runs/phase5-20261221T074435Z/` (git-ignored, 199 MB;
archive `runs/phase5-20261221T074435Z.tar.gz`).
