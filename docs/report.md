# When does prefill/decode disaggregation pay off?

**A same-host study of vLLM and NIXL on 2 and 4 RTX 4090s · December 2026**

## Executive summary

On the tested RTX 4090 pods, use **aggregated serving** if the main objectives are request
throughput or fast time to first token. Use **separate prefill and decode** if avoiding
streaming stalls matters enough to accept a slower first token and fewer requests per
second. That exception is measurable, but only under specific latency targets.

- **The KV handoff had no measured break-even.** The added time to first token exceeded
  prefill compute at every tested length. The same UCX TCP path delivered **335–689 MB/s
  for the 8B model** across three pods; on the fastest pod, transferring a 4,096-token
  prompt's KV still took **780 ms** versus **402 ms** to prefill it.
- **Decode isolation worked.** In Phase 3, 23–97% of requests in the aggregated 8B
  prefill-heavy sweeps saw a gap over 100 ms. Across the GPU-staged 1P1D sweeps for both
  models, none of roughly 2.5 million measured gaps exceeded 50 ms. Those sweeps did not
  cover the same full load range.
- **Adding two decode GPUs did not close the throughput gap.** With identical KV-cache
  budgets per engine, 1P3D reached **3.03 vs 4.52 req/s** on decode-heavy traffic and
  **6.30 vs 15.83 req/s** on ShareGPT in 256-request burst probes. At the same decode-heavy
  offered load of 3.39 req/s, it reduced p99 inter-token latency from **38.7 to 25.2 ms**
  but increased median time to first token from **77 to 241 ms**.
- **The SLO determines the winner.** On four GPUs, aggregated serving won 77 of 180 cells;
  1P3D won 5, all judged on the longest gap per request. Another 58 cells were undetermined
  and 40 had no qualifying configuration in the tested range.

![Four-GPU comparison: DP4 leads burst throughput and median TTFT; 1P3D has lower p99 ITL at 3.39 req/s](../results/phase7/four_gpu_tradeoff.png)

*Figure 1. Llama 3.1 8B on the Phase 6 pod. The left panel is achieved throughput from
256-request burst probes; the two latency panels are a separate matched-load sweep at
3.39 offered req/s. Source: [Phase 6 point summaries](../results/phase6/Llama-3.1-8B-Instruct/points.csv).*

## Architecture and experimental design

Prefill processes the prompt and builds the attention key/value cache (KV). Decode uses
that cache to generate tokens one step at a time. An **aggregated** replica does both on
the same GPU; a **disaggregated** deployment dedicates GPUs to each role so a long prefill
cannot directly occupy a decoder's GPU step.

In the split deployment, the client sends a streaming completion request to [vLLM's
reference proxy](../third_party/vllm/toy_proxy_server.py). The proxy asks a prefill engine
for one token, then forwards the returned KV metadata with the original request to a
decoder. The decoder pulls the blocks directly from the prefill engine using vLLM's
`NixlConnector` and NIXL's UCX backend. The proxy routes requests and relays the response;
it does not carry the KV payload. The aggregated target uses vLLM's internal data-parallel
balancer. The project implements orchestration, metrics collection and SLO analysis, not
an inference engine or a new transport.

| Comparison | Models and workloads | Controls |
| --- | --- | --- |
| Phases 3 and 5: **DP2 vs 1P1D**, same 2 GPUs within each session | Llama 3.2 1B and Llama 3.1 8B Instruct; ShareGPT, prefill-heavy and decode-heavy | Same vLLM settings within a session; Phase 5 reused the Phase 3 aggregated rate plan on a different pod |
| Phase 6: **DP4 vs 1P3D**, same 4 GPUs | 8B; decode-heavy and ShareGPT | Same engine args; **3,556,769,792 bytes** of KV cache (27,136 tokens) pinned and verified on all eight engine launches |

All GPU tests ran on single RunPod Secure Cloud hosts with 24 GB RTX 4090s. The performance
sessions used [vLLM 0.35.0, NIXL 1.5.2 and UCX 1.23.x](../configs/versions.env), BF16
weights and KV, no tensor parallelism, with CUDA graphs and `torch.compile`. Phase 1 used
eager mode for the first hardware smoke test: four 1B prompts matched the aggregated
reference with either GPU- or host-staged KV. Phase 2 validated the benchmark harness
locally against mock engines; its timings are not hardware evidence.

The [workloads](../configs/workloads.yaml) separate long prompts (4,096 input / 64 output
tokens) from long generations (256 / 1,024); ShareGPT varies prompt and output lengths.
[`vllm bench serve`](benchmarking.md) measures client-visible latencies through the serving
endpoint with Poisson arrivals. The harness warms up each workload, resets prefix caches
between points, and captures per-engine Prometheus deltas and queue/KV samples. Each sweep
point targets about 60 seconds of arrivals, subject to a request-count cap. Rates are
planned from burst probes (`rate=inf`, 64 requests in Phases 3 and 5, 256 in Phase 6). P/D
uses the aggregated offered rates where possible, capping high rates to avoid excessive
queueing. The resulting probe throughput, offered sweep rate and achieved sweep throughput
are distinct. In particular, some Phase 3 aggregated probes never queued and provide
lower bounds, not saturation rates.

## Transport: the path mattered more than the copy ceiling

| Session / variant | Observed KV READ path or test | Result |
| --- | --- | --- |
| Phase 1, upstream NIXL smoke | `tcp/eth0`, on CPU and GPU buffers | End-to-end transfer verified; four requests per staging variant, not a bandwidth benchmark |
| Phase 3, GPU / host staging | UCX TCP over `eth0`; host staging changes where the engine copies KV | **396–400 / 595–645 MB/s** fitted across the two models |
| Phase 5, T0 (GPU staging) | `tcp/eth0`, verified on 8B | **689 MB/s** (8B), **700 MB/s** (1B); selected for Phase 6 |
| Phase 5, T1 (loopback) | `tcp/lo`, verified on 8B | **686 MB/s** on 8B; moving off `eth0` did not improve it |
| Phase 5, T2 (all transports allowed) | `tcp/eth0` on 8B, not the intended `cuda_ipc` | **691 MB/s**, still TCP; no CUDA IPC result |
| Phase 5, T3 (shared memory + `cuda_copy`) | No usable UCX endpoint with this configuration | Engines exited with “Destination is unreachable”; no transfer result |
| Phase 5, T4 (8 NIXL threads vs 4) | `tcp/eth0`, verified on 8B | **664 MB/s**, no speedup |
| Phase 5, hardware copy probes | Peer access false; GPU-to-GPU via host, plus direct host↔GPU copies | **11.9–12.0 GB/s** GPU↔GPU, **12.9–13.4 GB/s** host↔GPU; these are copy ceilings, not NIXL throughput |
| Phase 6, T0 | `tcp/eth0` verified on 8B; all pairs reported `CNS` (peer access unavailable) | **335 MB/s** fitted for isolated transfers |

Sources: [Phase 1 checks](phase1_results.md#checks),
[Phase 3 transport and fit](phase3_results.md#kv-transfer-cost),
[Phase 5 UCX checks](../results/phase5/transport.txt),
[copy measurements](../results/phase5/hw/hw_bandwidth.txt),
[Phase 6 UCX check](../results/phase6/transport.txt). Phase 5's 1B protocol tables were
incomplete because C stdio was buffered; its bandwidth fit is measured, but its path is
not verified from those variant logs. The launcher now line-buffers engine output.

UCX logs identify the TCP READ as **software emulation**. The large gap between raw copy
bandwidth and NIXL bandwidth shows why PCIe copy tests are not a proxy for this serving
path. T0 was fastest on the Ryzen 9 7950X pod and slowest on the EPYC 7452 pod, while 8B
prefill time at 4,096 and 8,000 tokens was nearly unchanged. CPU-side transport overhead
is a plausible explanation; the hosts, topology and contention were not controlled.

## KV cost and the throughput trade-off

Each model stores two tensors (K and V) per layer, so bytes per token are
`2 × layers × KV heads × head dimension × bytes per element`. The observed transfers
match **32 KiB/token for 1B** and **128 KiB/token for 8B**, rounded up to 64-token blocks.
An 8B prompt of 4,096 tokens moves **512 MiB**; a 256-token prompt moves **32 MiB**.
The isolated-transfer fit is `time ≈ intercept + KV bytes / bandwidth`, using 8 lengths ×
5 repeats. For the 8B GPU-staged runs, R² was at least 0.998 across Phases 3, 5 and 6.

![Time to transfer the Llama 3.1 8B KV cache over UCX TCP versus local prefill](../results/phase7/kv_transfer_comparison.png)

*Figure 2. Solid lines show the median time to transfer the Llama 3.1 8B KV cache from the
prefill GPU to a decode GPU, one request at a time. The dashed line shows the time to
build the cache during local prefill in Phase 6. Neither is end-to-end TTFT. Legend
speeds are fits over individual transfers. At long prompts all three transfer curves
exceed prefill compute. The Phase 5 transfer at 64 tokens was shorter than prefill,
but added TTFT (35 ms) still exceeded prefill (20 ms). Source:
[Phase 3](../results/phase3/kv_model.json),
[Phase 5](../results/phase5/kv_model.json) and
[Phase 6](../results/phase6/kv_model.json) KV probe analyses.*

The model for a split deployment is:

`throughput ≤ min(prefill pool capacity, decode pool capacity, effective bandwidth / KV bytes per request)`

TTFT also pays for prefill, KV handoff and queueing along the request path. The dominant
cost changes with workload. In the [Phase 3 burst probes](phase3_results.md#capacity),
GPU-staged 1P1D reached 12–22% of DP2's observed throughput on prefill-heavy workloads,
56–65% on decode-heavy, and 63–72% on ShareGPT across the two models. Where DP2 did not
queue, these ratios are upper bounds relative to its saturated rate.

| Workload | Evidence | Interpretation |
| --- | --- | --- |
| **Long prompts, short outputs** | From Phase 3 to 5 the 8B path rose from 396 to 689 MB/s. GPU-staged 1P1D burst throughput rose from **0.697 to 1.072 req/s** (8B) and **2.69 to 4.71** (1B), still below DP2's reference **3.18** and **22.4**. At 0.796 offered req/s the 8B 1P1D median TTFT fell from **6.04 to 1.67 s**, vs **0.42 s** for Phase 5 DP2. | KV transfer and queueing dominate. A model using 92% of the measured link rate predicted 1.18 / 4.81 req/s for 8B / 1B, within 9% / 2% of observed. |
| **Short prompts, long outputs** | In Phase 6, at **1.13 offered req/s per decoding GPU**, DP4 at 4.52 total and 1P3D at 3.39 total peaked at **80–84% and 83–85%** decoder KV use, respectively, with no sweep preemptions. The P/D prefill GPU averaged **10%** utilization over the topology window (both workloads and bring-up), vs **64–68%** on its decoders. In the burst probe both topologies filled KV and preempted; 1P3D preempted more per decoder. | Removing one GPU from decode costs capacity. Equal per-GPU behavior suggests roughly **75%** of DP4 in steady state; the burst measured **67%**. The sweep did not locate either topology's steady-state ceiling. |
| **Mixed chat** | Phase 6 1P3D reached **6.30 vs 15.83 req/s** in the burst. Prefill peaked at **189 waiting requests** and **100% KV**, while decoder KV peaked at **62%**. In the sweeps, mean transfer time rose from **176 to 326 ms** (3.15 to 6.30 offered req/s), with about **31–33 MB** per request. | Shared KV transfer is a likely bottleneck, not established by a transport intervention. The burst moved 8.31 GB in 40.65 s (~204 MB/s across the benchmark); that average includes queueing and drain, and is not an independent link-capacity measurement. |

One failed optimization illustrates the difference between wire speed and serving speed:
**host-staged KV** in Phase 3 raised prefill-heavy burst throughput by 35% (8B) and 52%
(1B). At matched load it could cut TTFT by reducing queueing; in the isolated 8B test at
8,000 tokens, however, the extra copies largely erased the wire-time savings. In the 8B
sweeps, 33–48% of requests saw a gap over 100 ms and the longest gap was **675 ms**.
The gap sizes are consistent with GPU↔host copies inside engine steps; neither
faster wire transfer nor higher request throughput made this a substitute for decode
isolation. See [Phase 3 timing and stall measurements](phase3_results.md#benchmarks-against-the-aggregated-baseline)
and [Phase 5 capacity](phase5_results.md#capacity).

## Goodput: a smooth mean is not a smooth stream

**TTFT** is the wait for the first token. **TPOT** averages the remainder
(`(end-to-end latency − TTFT) / (output tokens − 1)`). **Worst gap** is the longest
client-visible interval between streamed chunks for a request. **ITL p99** is a percentile
across gaps, not a percentile of each request's maximum. A burst of several late chunks
can barely move average TPOT while breaking a worst-gap target.

A request meets an SLO if it meets both the TTFT and the selected token-timing threshold.
The [Phase 4 scorer](phase4_goodput.md#method) reports SLO-meeting requests per second and
compares the **offered rate at 90% attainment**. It interpolates the first crossing of
90%, reports bounds if it is not bracketed, and names a winner only when the estimated
rate intervals separate. `≥r` means the target held through the highest measured rate,
not that the true limit equals `r`; `<r` means it missed at the lowest measured rate.
The grid has 20 absolute threshold pairs and 25 scaled pairs based on each session's
lowest-rate aggregated point. The scaled thresholds need not be identical between pods.

| Data scored | P/D wins | Aggregated wins | Undetermined | None within tested range |
| --- | ---: | ---: | ---: | ---: |
| [Phase 4, using Phase 3 sweeps](../results/phase4/max_rate.csv) (540 cells) | 20 | 236 | 159 | 125 |
| [Phase 5 rerun](../results/phase5/goodput/max_rate.csv) (540 cells) | 37 | 225 | 154 | 124 |
| [Phase 6, 8B and two workloads](../results/phase6/goodput/max_rate.csv) (180 cells) | 5 | 77 | 58 | 40 |

P/D won **no TPOT cell** in any of these comparisons. The counts summarize the chosen
grid, not the probability that a real workload prefers a topology. Phase 4 also includes
host staging where measured, which won no cell; Phase 5 uses GPU staging over T0.

![Phase 6 absolute goodput map: two workloads and two token-timing criteria](../results/phase6/goodput/slo_map_Llama-3.1-8B-Instruct_absolute.png)

*Figure 3. Highest offered rate meeting the joint SLO for 90% of requests. Blue = DP4,
orange = 1P3D, grey = undetermined, white = neither qualifies within the tested range.
See the [Phase 4 map](../results/phase4/slo_map_Llama-3.1-8B-Instruct_absolute.png),
[Phase 5 map](../results/phase5/goodput/slo_map_Llama-3.1-8B-Instruct_absolute.png) and
[Phase 6 scaled map](../results/phase6/goodput/slo_map_Llama-3.1-8B-Instruct_scaled.png).*

- **1P1D on two GPUs:** at 1.02 offered req/s in the Phase 5 8B decode-heavy sweep,
  TTFT ≤ 1 s and worst gap ≤ 25 ms went from **0% to 100% attainment** for P/D across
  the two sessions; DP2 was about **3%** in Phase 5. On prefill-heavy traffic, Phase 5
  added P/D wins at roughly **4–5 s TTFT**, not the predicted 1 s.
- **1P3D on four GPUs:** the 25 ms decode-heavy target no longer qualified anywhere
  measured. At the scaled **34.84 ms** gap target and **362 or 724 ms** TTFT, 1P3D
  reached an estimated **2.45–2.49 req/s** vs DP4 below **1.13**. For ShareGPT at a
  **50 ms** gap and **1–5 s** TTFT, 1P3D reached **at least 6.30** vs DP4 **below 3.96**.
- **One stall can change a cell.** At 3.03 req/s, 40 P/D requests saw 51–62 ms gaps
  within a 10 ms window. For the 1 s TTFT / 50 ms gap cell, 1P3D attainment was **78.0%**
  there and **100%** at 3.39. The scorer flags this non-monotonicity and keeps the first
  miss (about **2.61 req/s**). That verdict is sensitive to the event, not evidence that
  1P3D cannot meet the target at 3.39 req/s. The stall's origin was not established.

Sources: [matched-load attainment](phase5_results.md#goodput-under-the-phase-4-slos),
[Phase 6 attainment data](../results/phase6/goodput/goodput.csv),
[pause analysis](../results/phase6/decode_pauses.txt).

## Predictions, correctness and repeatability

[Phase 4 recorded the predictions before the follow-up hardware runs](phase4_goodput.md#predictions-for-phases-5-and-6).
The main successes were explaining prefill-heavy throughput at the **actual** link rate
and predicting lower ITL tails without a TPOT goodput win. The largest misses were the
assumption that TCP bandwidth would reproduce across pods, the predicted 1P3D throughput
ratio, and the 25 ms gap win on four GPUs.

| Prediction | Verdict against the evidence |
| --- | --- |
| **P5.1** ~400 MB/s TCP reproducible | Miss: **689–700 MB/s**, with a stable aggregated baseline. |
| **P5.2** Link model explains prefill-heavy capacity | Supported at measured bandwidth; the faster prefill-limited regime was not reached. |
| **P5.3** Faster transport lowers TTFT toward aggregated | Direction supported; the 3 and 10 GB/s estimates were not tested. |
| **P5.4** Decode-bound capacity little changed; TTFT follows transfer time | Mixed: ShareGPT TTFT fell, but 8B decode-heavy burst throughput rose **21%** with a larger decoder KV cache (28,352 → 32,896 tokens). The cache is a confound, not a separately measured speedup. |
| **P5.5** More worst-gap wins; no TPOT win | Supported overall; ShareGPT wins did not extend to 250 ms TTFT, and new prefill-heavy wins required looser TTFT than predicted. |
| **P5.6** Shared-memory host staging retains stalls | Untested: T3 did not start. Phase 3 host-staged TCP is a different experiment. |
| **P6.1** 1P3D reaches 79–84% of DP4 on decode-heavy | Miss: **67% in the burst**; about **75%** is a steady-state inference from matched per-GPU load. |
| **P6.2** Lower ITL p99, higher TTFT over TCP | Direction supported; 1P3D ITL p99 **~25 ms** vs **~39–41 ms** at upper rates, and median TTFT higher than predicted. Fast-link case untested. |
| **P6.3** DP4 leads TPOT; 1P3D wins tight gap SLOs | Mixed: no 25 ms win; two wins at **34.84 ms** below the highest rate. Loose-gap cases often unbracketed. |
| **P6.4** Round-robin balances equal-size requests | Supported: counts differ by at most one; peak KV within 1–2 points on decode-heavy. ShareGPT has variable lengths. |
| **P6.5** ShareGPT 50 ms gap favors 1P3D, possibly link-limited near 10–11 req/s | Direction supported at loose TTFT; 1P3D qualified through **6.30**, DP4 missed at its lowest rate of **3.96**. The predicted DP4 bound of 2.2 was not tested. |

See the [Phase 5](phase5_results.md#predictions-from-phase-4-scored) and
[Phase 6](phase6_results.md#predictions-from-phase-4-scored) scorecards for the full
predictions and conditions.

**Output equivalence.** Phase 3 exact greedy matches fell to 14/32 (1B) and 16/32 (8B).
Phase 5 reproduced divergences between aggregated engines or between idle and loaded
aggregated runs, with no transfer in either comparison. Eager mode did not eliminate
divergence. In 102 of 107 divergences the alternative selected the reference's second
choice at the first differing token; the largest measured top-two margin was 0.188 nats.
Batch-invariant kernels restored **32/32 exact matches** for both aggregated controls
on both models. This supports batch-dependent numerics as the explanation and does not
support KV corruption as the cause. The batch-invariant test was on the aggregated
controls, not a universal proof of token identity in P/D.
[Control results](phase5_results.md#5d-output-equivalence-closed).

**Repeatability.** Phase 5 ran four trials per selected point: throughput, median TTFT
and p99 ITL generally had low variation, but aggregated prefill-heavy p99 ITL had
**4.9% CV**, p99 TTFT **11.2% CV**. Phase 6's two trials per selected point had
**0–0.2% throughput CV**, **0.3–1.9% median TTFT CV**, and up to **5.5% p99 TTFT CV**.
These are observed variation for selected points, not confidence intervals. A RunPod
reboot changed the driver mid-session; the Phase 6 comparison uses only the clean
restart on 595.112.13. Paired aggregated sweeps on the two drivers were close in
throughput and medians, but differed more in the tails; no split topology was run on
both drivers. [Phase 5 repeats: DP2](../results/phase5/Llama-3.1-8B-Instruct/agg/repeats.csv),
[1P1D](../results/phase5/Llama-3.1-8B-Instruct/pd_T0/repeats.csv) ·
[Phase 6 repeats](../results/phase6/repeats.txt) ·
[driver comparison](../results/phase6/driver_check.txt).

## Limits and what a faster link would change

- **No cross-host data, RDMA, NVLink or verified CUDA IPC.** These results describe
  TCP on the tested single-host pods. For long prompts, estimates from isolated prefill
  rates put transfer/recompute parity near **1.24 GB/s (8B)** and **1.83 GB/s (1B)**
  with GPU staging. These are byte-copy parity estimates, not serving break-even rates:
  fixed handoff latency, load, queueing and shared-bandwidth contention still matter.
- **With a faster link, prefill-heavy throughput and TTFT should improve first.** For
  example, moving 512 MiB of KV takes about **179 ms at 3 GB/s** or **54 ms at 10 GB/s**,
  before fixed overhead, versus **780 ms** measured on the fastest tested pod. These
  are model projections; no such links were benchmarked. Once the transfer stops
  dominating, one prefill GPU or the decoder pool can still cap throughput.
- **A faster link cannot add a decoder.** In the 8B decode-heavy comparison the matched
  per-GPU measurements and similar cache usage point to GPU allocation, so faster
  transfer alone is unlikely to remove the 1P3D/DP4 throughput difference. A different
  GPU type, memory budget or prefill/decode ratio was not tested.
- **Finite sweeps and different scheduling.** Per-topology rate grids only partly
  overlap; interpolation between short single-run points is not continuous capacity
  measurement. The proxy and vLLM DP balancer are different, especially for variable
  lengths. SLO scores are offline and do not simulate production admission control,
  prefix-cache hit rates or long-running traffic.

**Engineering implication:** verify the actual KV path and measure it under the intended
concurrency; match KV-cache budgets and compare the same offered loads; use a per-request
worst-gap target if user-visible stalls matter. In this experiment that procedure exposes
real but narrow reasons to disaggregate and makes clear where aggregation remains better.

## Evidence and reproduction

| Phase | Record |
| --- | --- |
| 1 — Hardware validation | [Results](phase1_results.md) · [smoke evidence](../results/phase1/) |
| 2 — Measurement harness | [Method and local walkthrough](benchmarking.md) |
| 3 — Baseline and KV accounting | [Results](phase3_results.md) · [sweeps and measured fits](../results/phase3/) |
| 4 — Goodput, predictions | [Analysis and prediction record](phase4_goodput.md) · [SLO data and maps](../results/phase4/) |
| 5 — Transport variants and controls | [Results](phase5_results.md) · [transport, repeats and equivalence evidence](../results/phase5/) |
| 6 — Equal-cache four-GPU comparison | [Results](phase6_results.md) · [sweeps, goodput and per-engine evidence](../results/phase6/) |

Figures 1 and 2 can be rebuilt from the committed CSV and JSON files, without a GPU, using
[`plot_report.py`](../results/phase7/plot_report.py) in the pinned CPU image:

```bash
VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh results/phase7/plot_report.py
```

Full per-request files and engine logs are retained in the original git-ignored run
archives; re-scoring a new SLO requires those inputs, not just the published point
summaries. The [project plan](project_plan.md) links the runbooks, and the
[cost ledger](../costs/ledger.csv) records **$14.79** in GPU rental (of **$100**
budgeted). The synthesis and figure generation required no additional rental.
