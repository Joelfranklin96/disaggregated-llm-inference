# Phase 6 results: 1 prefill + 3 decode (1P3D) vs 4 aggregated engines (DP4)

**Session:** 2026-12-21, RunPod Secure Cloud, one pod with 4x NVIDIA GeForce RTX 4090 (24 GB
each), pod `74qalexp9a55q2`. The analysed session is `phase6-20261221T145440Z`, run
unattended by `scripts/phase6_session.sh` (41 minutes, no step skipped). An earlier start on
the same pod was cut short by a host reboot that also changed the NVIDIA driver; it was
restarted from scratch so that every compared point ran on one driver (see "The host reboot
and the driver check").
**Outcome:** 27 steps, all passed. Every probe, sweep point and repeat completed with 0 failed
requests; all four capacity probes saturated; the KV transfer path was verified as TCP
(`tcp/eth0`, as planned); the pinned KV cache size was confirmed on all 8 engines.
**Cost:** $5.52 (1.55 h at $3.56/hr, restart included), recorded in `costs/ledger.csv`. Spent
to date: $14.79 of $100.

Evidence is in [`results/phase6/`](../results/phase6/) (artifact index at the end).

## Summary

- **Answer to the Phase 6 question: no.** With decode capacity as the limit, 1P3D neither
  beats nor matches DP4 on throughput or on goodput under the Phase 4 SLOs.
  - **Throughput:** 1P3D's capacity probe reached 3.03 req/s against DP4's 4.52 on
    `decode_heavy` (67%), and 6.3 against 15.8 on `sharegpt` (40%).
  - **Goodput:** DP4 is certainly best in 77 of 180 SLO cells, 1P3D in 5.
- **Why 1P3D loses capacity on decode-heavy traffic:** it decodes on 3 GPUs instead of 4, and
  the fourth (prefill) GPU averaged 10% utilization against 64-73% for every other GPU. At
  the same load per decoding GPU (1.13 req/s), a P/D decoder and a DP4 engine filled their KV
  caches equally (83-85% against 80-84%). **Inference:** without the burst effects of the
  probe, 1P3D would reach about 3/4 of DP4, not the 79-84% predicted.
- **Why 1P3D loses on ShareGPT:** with three decoders the KV link becomes the limit. Each
  request moves about 31 MB. Under concurrent transfers the link carried at most about
  200 MB/s in total (204 MB/s during the probe), well below the 335 MB/s of a single transfer.
  204 / 30.6 MB ≈ 6.7 req/s, close to the measured 6.3. The decoders were 26% full or less.
  **Hypothesis** (the numbers fit, but the session did not vary the link).
- **The KV link on this pod was the slowest yet: 335 MB/s** (Phase 3: 396-400, Phase 5: 689),
  on the slowest host CPU yet (AMD EPYC 7452, 2.35 GHz). This fits the Phase 5 hypothesis
  that UCX's CPU-emulated reads over TCP scale with the host CPU.
- **Latency:** 1P3D's TTFT is about 3x DP4's (p50 215-242 against 72-82 ms on decode-heavy).
  Its ITL p99 is lower at load (25 against 39-41 ms), as predicted.
- **Decode isolation remains P/D's only advantage, and it is weaker on this host.**
  - P/D's per-request worst gaps were 28-33 ms on decode-heavy, against 21-22 ms in Phase 5,
    so P/D met no 25 ms worst-gap SLO.
  - These pauses come from each decode engine, independently, a few times per request.
    **Hypothesis:** the slower CPU makes the CPU-side work in a decode step slower, as for
    the link.
  - Aggregated worst gaps are 37-65 ms on decode-heavy and up to 130 ms on ShareGPT. P/D's
    ShareGPT gaps never exceeded 31 ms.
- **Balance:** the proxy's round-robin kept the three decoders within ±1 request and 1-2
  points of KV usage at every point, as predicted. No sweep point preempted a request.
- **Repeatability:** the repeated midpoints varied by 0.0-0.2% (throughput), 0.3-1.9% (TTFT
  p50) and up to 5.5% (P/D TTFT p99).
- **Driver change:** the aggregated points run on both drivers agree within 1-4% on
  throughput and medians, so the change does not affect the results.

## Setup

| | Phase 5 (2x RTX 4090) | Phase 6 (4x RTX 4090) |
| --- | --- | --- |
| Host | AMD Ryzen 9 7950X (up to 5.9 GHz), 124 GB RAM | AMD EPYC 7452 (32 cores, 64 threads, up to 2.35 GHz), 503 GB RAM visible, 1 NUMA node ([`preflight.txt`](../results/phase6/preflight.txt)) |
| PCIe topology | `PHB` | GPU0-GPU1 and GPU2-GPU3 `PHB` (shared host bridge), other pairs `NODE`; no peer-to-peer (`CNS`) ([`hw/topology.txt`](../results/phase6/hw/topology.txt)) |
| Driver | 595.112.13 | 595.112.13 (first start: 595.112.07) |
| Software | vLLM 0.35.0, NIXL 1.5.2 | same image |
| Transport | T0: `UCX_TLS=tcp,cuda_copy` over `eth0` | same (T0) |
| KV cache per engine | aggregated 27,136 tokens; P/D decoder 28,352-32,896 (varied) | **pinned on every engine:** `--kv-cache-memory-bytes=3556769792` = 27,136 tokens |

- **Topologies.**
  - `4gpu_agg_dp4`: one vLLM server with `--data-parallel-size=4`; vLLM's internal balancer
    assigns requests to engines.
  - `4gpu_1p3d`: prefill on GPU0, decode on GPUs 1-3, behind vLLM's reference proxy, which
    sends request *i* to decoder *i* mod 3.
  - Both use the same engine arguments (test-checked).
  - All GPUs are in one NUMA node, so no transfer crosses sockets.
- **KV cache pin verified.** Every engine log (4 DP engines and 4 P/D engines) reports
  "reserved 3.31 GiB ... as specified by kv_cache_memory_bytes", that is, 424 blocks of 64
  tokens. This removes Phase 5's 16% launch-to-launch swing ([`engine_info.txt`](../results/phase6/Llama-3.1-8B-Instruct/pd_1p3d/engine_info.txt)).
- **Workloads and rates:**
  - Workloads: 8B `decode_heavy` (256 in / 1,024 out), then `sharegpt`. Each point has 60 s
    of arrivals.
  - Capacity probe: 256 requests at once (Phase 3 used 64).
  - DP4 rates: 25/50/75/100% of its probed capacity.
  - 1P3D rates: the same offered loads, with any rate above 1.25x its own capacity replaced
    by its capacity.
  - One repeated midpoint per configuration and workload.

## KV link on this pod

From the 1P3D KV probe, run one request at a time before the sweeps
([`kv_model.txt`](../results/phase6/kv_model.txt), [`transport.txt`](../results/phase6/transport.txt)).
UCX's READ path was `tcp/eth0`, as in Phase 5.

| Prompt tokens | KV MiB | Transfer ms | Prefill ms | Aggregated TTFT ms | P/D TTFT ms | Phase 5 P/D TTFT ms |
| --- | --- | --- | --- | --- | --- | --- |
| 64 | 8 | 26.4 | 20.8 | 25.2 | 77.3 | 55.4 |
| 256 | 32 | 100.1 | 26.6 | 31.1 | 157.4 | - |
| 1,024 | 128 | 398.7 | 95.2 | 99.8 | 527.9 | 310.0 |
| 4,096 | 512 | 1,615.4 | 401.2 | 410.9 | 2,054.1 | 1,206.4 |
| 8,000 | 1,000 | 3,108.2 | 845.1 | 859.6 | 3,992.9 | 2,405.9 |

![KV transfer vs prefill, Phase 6](../results/phase6/kv_probe_Llama-3.1-8B-Instruct.png)

- **Transfer time = 1.7 ms + bytes / 335 MB/s** (R² 1.000, 40 of 40 requests). There is no
  break-even at any length: transfer takes 1.3x the prefill it saves at 64 tokens and
  3.7-4.2x from 256 tokens up. It would match recompute at 1.24 GB/s, as in Phases 3 and 5.
- **Prefill time is the same as in Phases 3 and 5** (401 ms at 4,096 tokens), so the GPUs
  perform alike. Only the link changed: 335 MB/s, against 396-400 (Phase 3) and 689 (Phase 5).
- **The CPU hypothesis gains support.** The fastest link came with the fastest CPU (Ryzen
  7950X, 5.9 GHz) and the slowest with the slowest (EPYC 7452, 2.35 GHz). Phase 3's host CPU
  was not recorded. Three hosts are not a controlled test; this remains a hypothesis.
- A decode-heavy request moves 33.6 MB (4 blocks). Alone, that takes 100 ms; under load the
  mean was 119-144 ms ([`sweeps.txt`](../results/phase6/sweeps.txt)).

## Capacity

Capacity probes: 256 requests at once, rate=inf
([`balance.txt`](../results/phase6/balance.txt), [`summary.txt`](../results/phase6/summary.txt)):

| Workload | DP4 req/s | 1P3D req/s | 1P3D / DP4 | Preemptions per decoding GPU (DP4 / 1P3D) | Peak waiting |
| --- | --- | --- | --- | --- | --- |
| `decode_heavy` | 4.52 | 3.03 | 67% | 71-73 / 107-127 | DP4 43; 1P3D prefill 191, decode 61 |
| `sharegpt` | 15.83 | 6.30 | 40% | 0 / 0 | DP4 46; 1P3D prefill 189, decode 49 |

All four probes saturated: requests queued in every case, as the pass criterion requires.

**Decode-heavy: what limits 1P3D is the number of decoding GPUs.**
- The prefill GPU had almost nothing to do: 10% mean utilization during the P/D run against
  64-68% on the decoders and 69-73% on DP4's GPUs. Prefill KV usage stayed at 1-6% during the
  sweeps ([`gpu_util.txt`](../results/phase6/gpu_util.txt)).
- At the same load per decoding GPU, both configurations behaved alike:

| Point | Load per decoding GPU | Peak KV per GPU | Mean running per GPU | Preemptions |
| --- | --- | --- | --- | --- |
| DP4 at 4.52 req/s | 1.13 req/s | 80-84% | 15.3-15.6 | 0 |
| 1P3D at 3.39 req/s | 1.13 req/s | 83-85% | 15.1-15.3 | 0 |

- **Inference:** a P/D decoder and an aggregated engine hold about the same number of decode
  requests in the same KV cache. With equal per-GPU capacity, 1P3D's steady-state capacity
  is about 3/4 of DP4's.
- The burst probe gives 67%, lower than that. With 256 requests at once, 1P3D's decoders
  preempted more (107-127 against 71-73 per GPU). The prefill engine's KV cache also filled
  (99%) with requests waiting to be pulled, so 191 requests queued at prefill. Neither sweep
  went past these rates, so the exact steady-state capacities are not measured.
- **DP4 reached 4.52, more than the predicted 4.1.** That prediction was 2 x Phase 3's DP2
  capacity (2.03), measured with a 64-request probe that did not saturate the aggregated
  engines. Per engine, the 256-request probe gives 1.13 req/s against 1.02.

**ShareGPT: the link limits 1P3D.**
- Per-request KV is about 31 MB (30.6-32.6 MB), so a ShareGPT request costs the link about as
  much as a decode-heavy one, but ShareGPT's capacity is 3.5x higher.
- In the probe, the link carried 8.3 GB in 40.7 s, that is 204 MB/s on average, with the
  prefill engine's KV cache full (100%) and 189 requests waiting there. The decoders peaked
  at 34-62% KV.
- At 6.3 req/s, the mean transfer took 326 ms (p99 4.3 s) against 176 ms at 3.15 req/s, while
  decoder KV stayed at 20-26%.
- **Hypothesis:** concurrent transfers share about 200 MB/s on this host, below a single
  transfer's 335 MB/s, perhaps because the CPU-emulated reads compete for the same slow
  cores. 1P3D's ShareGPT capacity (6.3 req/s, 40% of DP4) is then the link's capacity:
  200 MB/s / 30.6 MB ≈ 6.5 req/s. Phase 4 had predicted a link limit near 10-11 req/s at
  400 MB/s.

## Latency at the same offered load

p50 / p99 in ms ([`sweeps.txt`](../results/phase6/sweeps.txt),
[`itl_stalls.txt`](../results/phase6/itl_stalls.txt)):

| Workload, rate | Mode | TTFT | ITL | E2E p50 |
| --- | --- | --- | --- | --- |
| `decode_heavy`, 1.13 req/s | DP4 | 72 / 80 | 17.4 / 18.7 | 17,959 |
| | 1P3D | 215 / 348 | 17.6 / 19.7 | 18,218 |
| `decode_heavy`, 2.26 req/s | DP4 | 75 / 93 | 18.2 / 25.7 | 18,883 |
| | 1P3D | 221 / 406 | 18.5 / 22.6 | 19,353 |
| `decode_heavy`, 3.39 req/s | DP4 | 77 / 101 | 18.8 / 38.7 | 19,886 |
| | 1P3D | 242 / 507 | 20.5 / 25.2 | 21,366 |
| `decode_heavy`, 4.52 req/s | DP4 | 82 / 112 | 20.4 / 40.8 | 21,486 |
| `sharegpt`, 3.96 req/s | DP4 | 57 / 131 | 17.0 / 20.3 | 2,748 |
| | 1P3D | 241 / 1,079 | 17.1 / 19.2 | 2,998 |
| `sharegpt`, 6.3 req/s | 1P3D | 301 / 1,541 | 17.4 / 20.2 | 3,563 |
| `sharegpt`, 7.92 / 15.8 req/s | DP4 | 59 / 125, 63 / 136 | 17.3 / 37.0, 18.0 / 49.9 | 3,091, 3,199 |

| TTFT p99 | ITL p99 |
| --- | --- |
| ![p99 TTFT](../results/phase6/Llama-3.1-8B-Instruct/p99_ttft_ms.png) | ![p99 ITL](../results/phase6/Llama-3.1-8B-Instruct/p99_itl_ms.png) |

Also: [median E2E](../results/phase6/Llama-3.1-8B-Instruct/median_e2el_ms.png).

- **TTFT is about 3x worse with P/D.** On decode-heavy, 1P3D's p50 of 215 ms at 1.13 req/s is
  the unloaded 157 ms (prefill, 100 ms transfer, proxy hop) plus queueing. DP4 stays at
  72-82 ms up to its capacity. On ShareGPT, P/D's TTFT p99 reaches 1.1-1.5 s, from the
  queueing transfers.
- **ITL p99 is lower with P/D at load** (22.6-25.2 against 25.7-40.8 ms on decode-heavy;
  18.9-20.2 against 20.3-49.9 ms on ShareGPT). Aggregated engines mix arriving prefills into
  decode steps; P/D decoders do not.
- **End-to-end latency is 1-7% higher with P/D on decode-heavy** at the same rate: the higher
  TTFT outweighs the smoother decode. With 1,024 output tokens, E2E is dominated by the
  median ITL, which is nearly equal (17.4-20.5 ms).
- No sweep point preempted a request. The largest single gaps were 65 ms (DP4) and 62 ms
  (1P3D) on decode-heavy, and 130 ms (DP4) and 31 ms (1P3D) on ShareGPT.

## Worst gaps and decode pauses

Each request's single largest inter-token gap
([`worst_gaps.txt`](../results/phase6/worst_gaps.txt), from
[`scripts/worst_gaps.py`](../results/phase6/scripts/worst_gaps.py)):

| Point | DP4 p50 / p90 (ms) | 1P3D p50 / p90 (ms) | Share of 1P3D requests above 25 / 35 ms |
| --- | --- | --- | --- |
| `decode_heavy` 1.13 req/s | 37.2 / 37.8 | 28.1 / 28.6 | 85% / 0% |
| `decode_heavy` 2.26 req/s | 39.0 / 40.2 | 27.8 / 30.9 | 84% / 0% |
| `decode_heavy` 3.03 req/s | - | 33.4 / 52.4 | 97% / 30% |
| `decode_heavy` 3.39 req/s | 40.8 / 59.4 | 31.2 / 35.0 | 100% / 10% |
| `decode_heavy` 4.52 req/s | 43.1 / 64.1 | - | - |
| `sharegpt` 3.96 req/s | 26.1 / 79.8 | 22.3 / 27.3 | 16% / 0% |
| `sharegpt` 6.3 / 7.92 req/s | 47.5 / 80.9 (7.92) | 22.7 / 27.0 (6.3) | 19% / 0% |

For comparison, Phase 5's 1P1D had worst gaps of 20.7 / 21.1 ms (p50 / p90) at 0.508 req/s
and 22.5 / 24.4 ms at 1.02 req/s on decode-heavy, with a faster CPU and link, and more load
per decoder than Phase 6's 0.38 req/s per decoder at 1.13.

**Where the gaps come from** ([`decode_pauses.txt`](../results/phase6/decode_pauses.txt),
[`scripts/decode_pauses.py`](../results/phase6/scripts/decode_pauses.py)):
- **Aggregated:** gaps longer than 1.3x the median ITL occur about once per request arriving
  at the same engine (5.7, 11.3, 16.3 and 21.6 per request, against 5.1, 10.6, 16.8 and 23.8
  arrivals). Each arriving prefill slows one decode step to about 37-43 ms, as in
  Phases 3 and 5.
- **P/D:** a request sees 4-5 such gaps whatever the rate (4.1 to 5.4), while arrivals per
  decoder rise from 6.8 to 23.8. Grouped by decoder, each pause delays most of the requests
  on that decoder (a median of 5.5-18), so it is a pause of the whole engine.
  - At 1.13 req/s, none of these pauses coincide with a pause on another decoder (chance:
    1%), so they come from each decode engine separately, not from the shared proxy or
    client.
  - From 2.26 req/s, 11-23% coincide (chance: 1-2%), so a shared component adds some.
  - At low load there are 15-18 pauses per decoder for 22-23 arriving requests, so the
    pauses may be tied to incoming KV transfers, as Phase 5 guessed. At higher load they
    do not grow with arrivals.
  - **Hypothesis:** CPU-side work in the decode engine (scheduling, NIXL and UCX progress
    when a transfer completes) occasionally delays a step. On this slower CPU the delay is
    about 1.6x the median ITL, against about 1.2x in Phase 5. The session cannot separate
    the CPU from the slower link.
- **One shared stall at 3.03 req/s.** 15.5 s into the run, all 40 requests running on all
  three decoders got a 51-62 ms gap within the same 10 ms. It is the only gap above 45 ms
  in any P/D decode-heavy point, and it alone moves that point's p90 worst gap to 52 ms and
  30% of requests above 35 ms. Because it hit every decoder at once, its source is outside
  the individual engines (proxy, client or host); the data cannot say which. It explains
  why 3.03 req/s looks worse than 3.39 req/s.

## Balance

Per decoding unit, lowest-highest over the units of each point
([`balance.txt`](../results/phase6/balance.txt), from `pdcluster-bench balance`):

| Point | Requests per unit (DP4 / 1P3D) | Peak KV (DP4 / 1P3D) |
| --- | --- | --- |
| `decode_heavy` 1.13 req/s | 16-18 / 22-23 | 20-26% / 28-30% |
| `decode_heavy` 2.26 req/s | 33-35 / 45-46 | 42-45% / 54-56% |
| `decode_heavy` 3.39 req/s | 50-51 / 67-68 | 58-61% / 83-85% |
| `sharegpt` 3.96 req/s | 53-63 / 79-80 | 10-12% / 15-20% |
| `sharegpt` 7.92 / 6.3 req/s | 106-131 / 126 | 17-21% / 20-26% |

- **1P3D:** round-robin keeps the decoders within ±1 request at every point, and within 1-2
  points of KV usage on decode-heavy, where every request is the same size. On ShareGPT the
  KV spread is wider (up to 7 points), because request lengths vary.
- **DP4:** vLLM's balancer assigns by load, not count: within ±1 request on decode-heavy,
  and spreads of 53-63 to 141-159 requests on ShareGPT, with KV within 2-8 points.
- Neither configuration preempted a request at any sweep point. Both probes preempted, as
  intended.

## Goodput under the Phase 4 SLOs

Same tool, SLO grid and 90% attainment target as Phases 4 and 5
([`goodput.txt`](../results/phase6/goodput/goodput.txt)). Blue means DP4, orange 1P3D, grey
undetermined (the rate intervals overlap), white none (neither meets the SLO at its lowest
rate).

![Phase 6 SLO map, absolute](../results/phase6/goodput/slo_map_Llama-3.1-8B-Instruct_absolute.png)

Also: the [scaled SLO map](../results/phase6/goodput/slo_map_Llama-3.1-8B-Instruct_scaled.png)
and [attainment curves](../results/phase6/goodput/attainment_Llama-3.1-8B-Instruct.png).

Of 180 cells (2 workloads x 45 SLOs x 2 criteria):

| | DP4 best | 1P3D best | Undetermined | None |
| --- | --- | --- | --- | --- |
| `decode_heavy`, TPOT (45) | 19 | 0 | 26 | 0 |
| `decode_heavy`, worst gap (45) | 18 | 2 | 12 | 13 |
| `sharegpt`, TPOT (45) | 28 | 0 | 12 | 5 |
| `sharegpt`, worst gap (45) | 12 | 3 | 8 | 22 |
| **Total (180)** | **77** | **5** | **58** | **40** |

- **1P3D's five wins:**
  - `decode_heavy`, scaled worst gap ≤ 34.84 ms (2x the unloaded ITL) at TTFT ≤ 362 and
    ≤ 724 ms: 1P3D 2.45-2.49 req/s, DP4 below its lowest rate (1.13).
  - `sharegpt`, absolute worst gap ≤ 50 ms at TTFT ≤ 1, 2 and 5 s: 1P3D at least 6.3 req/s,
    DP4 below 3.96.
- **DP4's wins:**
  - every determinable TPOT cell;
  - the tight-TTFT columns (≤ 250 ms on decode-heavy, ≤ 500 ms on ShareGPT) wherever
    either configuration meets the SLO, because 1P3D's TTFT p90 is too high;
  - decode-heavy worst gap ≤ 50 ms, where 1P3D's limit (2.59-2.61 req/s, lowered by the
    single shared stall at 3.03) falls below DP4's (3.35).
- **No configuration meets a 25 ms worst gap at its lowest rate** on decode-heavy (Phase 5:
  1P1D did, up to 1.39 req/s). This is the pause shift described above.
- **Undetermined cells** are mostly loose SLOs that both configurations meet at their highest
  measured rate (DP4 ≥ 4.52, 1P3D ≥ 3.39 on decode-heavy). Given the capacity results, DP4
  would most likely win them too; the data does not show it.

## Predictions from Phase 4, scored

The predictions were written in Phase 4 (`docs/phase4_goodput.md`), assuming 28,352 tokens per
decoder and a 400 MB/s link. The runbook adjusted P6.1 for the pinned 27,136 tokens (3.1-3.25
req/s); the originals are scored.

| Prediction | Outcome |
| --- | --- |
| **P6.1** DP4 about 4.1 req/s; 1P3D about 3.2-3.4 req/s; 1P3D reaches 79-84% of DP4 | **Direction right, ratio too high.** DP4 4.52 (+10%: the old 64-request probe underestimated it), 1P3D 3.03 (below both the original and the adjusted range), 67% in the burst probe. The equal per-GPU KV usage at 1.13 req/s per decoding GPU points to about 75% in steady state (inference). |
| **P6.2** At top rates, 1P3D ITL p99 about 22-23 ms vs DP4's 38-41; TTFT p50 about 190-200 ms vs 70-78; with Phase 5's fastest transport, TTFT within 30 ms of DP4 | **Confirmed in shape.** ITL p99 24.6-25.2 vs 38.7-40.8 ms. TTFT p50 215-242 vs 72-82 ms, higher than predicted, matching the slower link (335 MB/s). The fast-transport part was not testable: no faster transport exists on these GPUs (Phase 5). |
| **P6.3** Goodput: DP4 wins TPOT; 1P3D wins worst gap ≤ 25 ms at low load (1.6-1.7 req/s) and 27-35 ms up to capacity (about 3.4); DP4 wins ≥ 50 ms; TTFT ≤ 250 ms limits 1P3D to about 1.6 req/s | **Mixed.** TPOT: confirmed (DP4 wins every determinable cell). ≤ 25 ms: **wrong**, neither configuration meets it (P/D worst gaps 28 ms). 27-35 ms: **partly**, 1P3D wins at 34.84 ms up to 2.45-2.49 req/s, not up to capacity. ≥ 50 ms: confirmed at 50 ms (3.35 vs 2.59-2.61); at 100-200 ms undetermined (both meet it at their highest rates). TTFT ≤ 250 ms: 1P3D at 1.33 req/s (lower, as the prediction allowed for a queueing link). |
| **P6.4** Round-robin keeps decoders within ±1 request and peak KV within a few percent | **Confirmed.** ±1 request at every point; KV within 1-2 points on decode-heavy, up to 7 on ShareGPT. |
| **P6.5** ShareGPT: no capacity verdict; 1P3D wins worst gap ≤ 50 ms; DP4 below about 2.2 req/s; 1P3D's 90% rate several times higher, limited by decode GPUs or the link near 10-11 req/s | **Mostly confirmed.** 1P3D wins worst gap ≤ 50 ms at TTFT ≥ 1 s (≥ 6.3 vs < 3.96 req/s); DP4's limit is below its lowest rate (3.96), consistent with < 2.2. 1P3D's limit is the link, as one alternative predicted, but at about 6.3 req/s, because the link ran at 335 MB/s and about 200 MB/s under concurrency. At TTFT ≤ 500 ms neither configuration wins: P/D's TTFT is too high. A capacity verdict was measured after all: DP4 15.8 vs 1P3D 6.3 req/s. |

**Pass criteria:** both configurations healthy; every point completed with 0 failed requests;
all four probes saturated; per-decoder balance reported. **All met.**

## Repeatability and the driver check

**Repeated midpoints**, 2 runs each, coefficients of variation
([`repeats.txt`](../results/phase6/repeats.txt)):

| Point | req/s | TTFT p50 | TTFT p99 | ITL p99 |
| --- | --- | --- | --- | --- |
| DP4 `decode_heavy` 2.26 | 0.2% | 1.9% | 1.1% | 1.0% |
| DP4 `sharegpt` 7.92 | 0.1% | 0.7% | 1.8% | 0.2% |
| 1P3D `decode_heavy` 2.26 | 0.0% | 0.3% | 5.5% | 0.2% |
| 1P3D `sharegpt` 3.96 | 0.0% | 0.6% | 0.5% | 0.8% |

These agree with Phase 5's bounds: medians within 2-3%, tails within about 10%.

### The host reboot and the driver check

- The first start (`phase6-20261221T142323Z`, 14:23 UTC) ran on driver 595.112.07.
- At 14:40:30 the engines received SIGTERM, and the RunPod host rebooted at about 14:44.
  There was no out-of-memory kill: `oom_kill` was 0, and the container limit was 401 GB.
- The pod came back with driver 595.112.13. The session resumed and finished one more point
  on the new driver.
- The owner then chose to restart the whole session on the new driver, so that every
  compared point ran on one driver. The analysed session (`phase6-20261221T145440Z`) started
  at 14:54:40 and finished at 15:36.

The aggregated points completed on the old driver before the reboot were paired with the
new session's by plan position ([`driver_check.txt`](../results/phase6/driver_check.txt), from
[`scripts/driver_check.py`](../results/phase6/scripts/driver_check.py); old session's log and
preflight in [`driver_07/`](../results/phase6/driver_07/)):

| Point | req/s .07 / .13 | TTFT p50 | TTFT p99 | ITL p50 | ITL p99 |
| --- | --- | --- | --- | --- | --- |
| `decode_heavy` probe | 4.47 / 4.52 | 1,124 / 1,183 | 1,813 / 1,863 | 21.9 / 21.9 | 112 / 114 |
| `sharegpt` probe | 16.13 / 15.83 | 1,010 / 1,063 | 1,799 / 1,653 | 19.7 / 19.7 | 188 / 189 |
| `decode_heavy` 2.24 / 2.26 | 1.72 / 1.74 | 75.5 / 75.2 | 90.7 / 93.3 | 18.2 / 18.2 | 25.5 / 25.7 |
| `decode_heavy` 4.47 / 4.52 | 3.38 / 3.42 | 79.9 / 81.9 | 135 / 112 | 20.2 / 20.4 | 40.7 / 40.9 |
| `sharegpt` 8.07 / 7.92 | 6.78 / 7.04 | 58.7 / 58.7 | 128 / 125 | 17.3 / 17.3 | 36.8 / 37.0 |

Throughput and medians agree within 1-4% (the two plans' rates differ by up to 2%; probe
TTFTs within 6%). Some
tails differ more, for example TTFT p99 135 against 112 ms at the top decode-heavy point.
That is within the tail noise seen in Phase 5's repeats (up to 11%) and goes both ways. **The
driver change does not affect the results.** No P/D point ran on the old driver.

## Limits of these results

- **One host, one link speed.** The TCP link was 335 MB/s here and 689 MB/s in Phase 5.
  1P3D's ShareGPT capacity and TTFT depend on it; decode-heavy capacity does not. On a faster
  link, P/D's ShareGPT capacity would rise, but its decode-heavy capacity would stay at about
  3/4 of DP4's.
- **Two changes from Phase 5 at once:** the CPU and the link speed both got worse. The larger
  P/D pauses fit either; the CPU explanation for both is a hypothesis.
- **The steady-state capacity ratio (about 75%) is inferred**, not measured: neither sweep went
  past the probe-derived rates, and the probe's bursts favour DP4.
- **Single 60 s points** (except the repeated midpoints). The one shared stall at 3.03 req/s
  shows how one event can decide a point's tail and its goodput cells.
- **One model, 24 GB GPUs.** With more KV memory per GPU the decode limit moves, but the
  1P3D/DP4 ratio of decoding GPUs (3 to 4) does not.
- **Different balancers** (proxy round-robin vs vLLM's DP balancer). Both balanced well, so
  this does not affect the comparison.

## Operational lessons

- **A host can reboot during a session.** The RunPod host rebooted and changed the driver
  mid-run. The session's resume logic (`bench run` skips points with a `summary.json`)
  worked, but mixing drivers would have weakened the comparison. A clean restart cost about
  25 minutes (about $1.50). Recording the driver in every preflight made the change visible.
- **The time estimate was conservative:** 41 minutes against 60-75 planned. Billed time
  (1.55 h, $5.52) was below the $6-7.50 estimate despite the restart.
- **4x RTX 4090 Secure Cloud pods are scarce.** The first create was refused ("no instances
  available"), which costs nothing; a later attempt succeeded.
- **The dry run cannot show the real price.** RunPod returns it only on create. `create`
  terminates the pod if the price is above `--max-rate`, and computes the stop time at
  `--yes`. The runbook was corrected.
- **`pkill -f` matched its own ssh command:** a pattern that also appeared in a later command
  on the same command line killed the ssh session itself. Separate commands avoid it.
- **Docker Desktop dropped out of WSL again** during local plotting; a restart fixed it.

## Artifact index (`results/phase6/`)

| File | Content |
| --- | --- |
| `summary.txt` | Pass/fail and duration per step |
| `session.log` | Full console output of `scripts/phase6_session.sh` |
| `preflight.txt` | Host CPU, GPUs, driver, topology and package versions |
| `hw/topology.txt` | `nvidia-smi topo -m` and `-p2p r` for the 4 GPUs |
| `gpu.csv`, `gpu_util.txt` | Utilization, memory and power per GPU every 5 s; mean utilization per topology (`scripts/gpu_util.py`) |
| `transport.txt` | Expected and observed UCX READ path, bytes/token check, transfer fit |
| `kv_model.txt`, `kv_model.json`, `kv_probe.csv`, `kv_probe_<model>.png` | KV probe per prompt length and the transfer fit |
| `sweeps.txt` | Every sweep point, both configurations |
| `balance.txt`, `balance.csv` | Requests, preemptions, running requests and KV usage per decoding unit, every point |
| `repeats.txt` | Coefficients of variation of the repeated midpoints |
| `itl_stalls.txt` | Inter-token gap counts per sweep point (Phase 3's `itl_stalls.py`) |
| `worst_gaps.txt`, `decode_pauses.txt` | Per-request worst gaps; pause counts, coincidence across decoders and long gaps (`scripts/worst_gaps.py`, `scripts/decode_pauses.py`) |
| `driver_check.txt` | Old vs new driver, aggregated points (`scripts/driver_check.py`) |
| `driver_07/` | Log and preflight of the first start, on driver 595.112.07 |
| `goodput/` | `goodput.txt`, `goodput.csv`, `max_rate.csv`, SLO maps and attainment plot (Phase 4 tool) |
| `<model>/points.csv` | Every sweep and probe point with engine and NIXL metrics (`pdcluster-bench summarize`; repeats excluded) |
| `<model>/*.png` | p99 TTFT, p99 ITL and median E2E against request rate, per workload |
| `<model>/{agg_dp4,pd_1p3d}/` | `commands.txt`, `engine_info.txt`, `plan_*.json`, `repeats.csv`; 1P3D also `kv_probe.json`, `transport.txt` / `.json` |

Per-point `bench.json` files, engine logs (with the UCX tables) and Prometheus dumps stay in
`runs/phase6-20261221T145440Z/` (git-ignored; archive `runs/phase6-20261221T145440Z.tar.gz`).
The first start's raw data is in `runs/phase6-20261221T142323Z/`.
