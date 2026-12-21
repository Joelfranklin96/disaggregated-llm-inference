# Phase 4: goodput under latency SLOs (Phase 3 data, local)

**Question:** taking both latency targets into account, is there any range of time-to-first-token
(TTFT) and inter-token SLOs where 1P1D beats aggregated serving on the Phase 3 data?

**Answer: yes, but only when the SLO limits the worst inter-token gap of each request, and only
for the 8B.** With KV over UCX TCP, 1P1D sustains a higher request rate than the aggregated
DP2 baseline at 90% SLO attainment in these cases:

- **8B `sharegpt`, worst gap ≤ 25-50 ms, TTFT ≥ 0.5 s.** Aggregated misses the SLO even at its
  lowest measured rate (76% of requests at 1.11 req/s with TTFT ≤ 1 s and gaps ≤ 50 ms). 1P1D
  meets it for 100% of requests at every rate it ran, up to 3.32 req/s.
- **8B `decode_heavy`, worst gap ≤ 25 ms** (and ≤ 26-35 ms on the scaled grid). Here 1P1D wins
  only at low load: it meets the SLO up to about 0.56 req/s, while aggregated meets it for 2.5%
  of requests at 0.508 req/s.

Everywhere else the aggregated baseline wins, or the measured rates cannot decide. That covers
every SLO on per-request mean time per output token (TPOT), every 1B absolute SLO and all of
`prefill_heavy`. On `prefill_heavy`, the 8B aggregated engines stall (about 210 ms gaps) and
1P1D is link-bound (TTFT of seconds), so mostly neither configuration reaches 90%.

The SLO criterion decides the outcome. P/D never wins on TPOT, because aggregated decode is
just as fast on average. It wins only where the SLO punishes the occasional long gap that a
new request's prefill inserts into the aggregated engines' decode steps.

**Source:** the 51 Phase 3 sweep points (`runs/phase3-20261218T232403Z/`, about 12,700
requests, 0 failed), scored by `pdcluster-bench goodput`. Evidence is in
[`results/phase4/`](../results/phase4/). No GPU time was used. **Cost: $0.**

## Method

For every request in every `bench.json`:

- **TTFT** as measured by `vllm bench serve` through the router (P/D) or the engine (aggregated).
- **TPOT**: \((\text{E2E} - \text{TTFT}) / (\text{output tokens} - 1)\), the formula
  `vllm bench serve --goodput` uses, so 0 for single-token outputs.
- **Worst gap**: the longest interval between streamed chunks (the maximum of `itls`).

A request meets an SLO (T, G) if TTFT ≤ T and its token criterion ≤ G. Failed requests never
meet one (there were none). Per point and SLO, `goodput.csv` records the attainment (the share
of requests meeting the SLO, plus TTFT alone) and the goodput (meeting requests per second of
benchmark duration).

SLO grids:

- **Absolute:** TTFT ∈ {0.25, 0.5, 1, 2, 5} s × gap ∈ {25, 50, 100, 200} ms (20 SLOs).
- **Scaled:** {1.5, 2, 3, 5, 10} × {1.5, 2, 3, 5, 10} multiples of the "unloaded" median TTFT
  and median inter-token gap (25 SLOs). Both are taken from the lowest-rate aggregated point of
  the same model and workload, which runs at 25% of aggregated capacity, so it is lightly loaded
  rather than truly unloaded:

| Baseline (median) | 1B TTFT | 1B gap | 8B TTFT | 8B gap |
| --- | --- | --- | --- | --- |
| `sharegpt` | 14.4 ms | 3.3 ms | 52.4 ms | 16.9 ms |
| `prefill_heavy` | 89.7 ms | 3.5 ms | 426.5 ms | 17.3 ms |
| `decode_heavy` | 17.8 ms | 3.5 ms | 69.1 ms | 17.3 ms |

**Maximum rate at 90% attainment** (`max_rate.csv`), per configuration, workload and SLO: the
offered request rate at which attainment first falls below 90%, interpolated linearly between
the two measured rates around the crossing. If the crossing is outside the measured rates, the
result is "not bracketed" and is reported as a bound. `>=r` means every measured rate up to r
met the target. `<r` means even the lowest measured rate r missed it. No attainment curve went
back above 90% after first falling below it (`monotonic_*` is true everywhere).

**Which configuration wins an SLO.** Each configuration's maximum rate is an interval: a
point if bracketed, [r, ∞) if `>=r`, and [0, r) if `<r`. A configuration wins only if its
interval lies entirely above every other configuration's. Otherwise the verdict is
"undetermined", or "none" if every configuration misses the target at its lowest rate. Both
configurations use the same 2 GPUs, so rates are compared directly.

Choices made while implementing, and why:

- **TPOT is not the mean of `itls`.** For the 1B, streamed chunks sometimes carry several
  tokens (in 8-98% of requests per configuration, none for the 8B). `itls` then has fewer
  entries than output tokens − 1, and its mean exceeds the TPOT by up to 19% (median ratio
  1.000). The plan treated them as equal; the tool uses vLLM's formula. The worst gap is still
  the longest client-visible gap.
- **Single-token outputs** (17-19% of 1B ShareGPT requests, which end at EOS immediately; 1 per
  8B ShareGPT point) have no gaps and meet any token criterion, as in vLLM's `--goodput`.
- **Capacity probes are not used as upper bounds.** It is tempting to cap a configuration's
  "`>=r`" interval at its rate=inf probe throughput. That would have turned 147
  "undetermined" cells into aggregated wins (and no P/D win into anything else), but the probe
  is not a sustained capacity. 1B
  1P1D on `decode_heavy` sustained 9.86 req/s at 10.6 offered, above its 9.19 req/s probe. 1B
  `sharegpt` sustained 16.1 at 17.3 offered (probe 14.4). A 64-request burst's throughput is
  set by its longest requests and by transfer queueing, not by steady-state capacity. Only
  where there is independent evidence of a hard limit is it used below, in prose: 8B
  `decode_heavy`, whose decode KV cache was 89-100% full.
- **Rates are offered rates** (`request_rate`), not achieved throughput.

## Results

![8B SLO map, absolute grid](../results/phase4/slo_map_Llama-3.1-8B-Instruct_absolute.png)

Each cell shows each configuration's maximum rate at 90% attainment. The colour shows the
configuration that certainly sustains the highest rate: blue aggregated, orange 1P1D with
GPU-staged KV, green 1P1D with host-staged KV, grey undetermined, white none. The verdict
counts per model, workload, grid and criterion, and every SLO that P/D wins, are listed in
[`goodput.txt`](../results/phase4/goodput.txt). The other maps are
[8B scaled](../results/phase4/slo_map_Llama-3.1-8B-Instruct_scaled.png),
[1B absolute](../results/phase4/slo_map_Llama-3.2-1B-Instruct_absolute.png) and
[1B scaled](../results/phase4/slo_map_Llama-3.2-1B-Instruct_scaled.png).

![8B attainment vs offered rate](../results/phase4/attainment_Llama-3.1-8B-Instruct.png)

### At the same offered load

Where both modes ran at the same rate, no interpolation is needed. The 8B, attainment
(aggregated / 1P1D with GPU-staged KV), from `goodput.csv`:

| Workload, rate | SLO | TPOT criterion | Worst-gap criterion |
| --- | --- | --- | --- |
| `sharegpt`, 1.11 req/s | TTFT ≤ 1 s, gap ≤ 50 ms | 100% / 100% | 76% / 100% |
| `sharegpt`, 3.32 req/s | TTFT ≤ 1 s, gap ≤ 50 ms | 100% / 100% | 58% / 100% |
| `sharegpt`, 3.32 req/s | TTFT ≤ 0.25 s, gap ≤ 100 ms | 100% / 62% | 98% / 62% |
| `decode_heavy`, 0.508 req/s | TTFT ≤ 1 s, gap ≤ 25 ms | 100% / 100% | 2.5% / 100% |
| `decode_heavy`, 1.02 req/s | TTFT ≤ 1 s, gap ≤ 25 ms | 100% / 100% | 1.6% / 0% |
| `prefill_heavy`, 0.796 req/s | TTFT ≤ 5 s, gap ≤ 200 ms | 100% / 31% | 77% / 31% |

1P1D with host-staged KV on the last row: 96% (TPOT) and 85% (worst gap).

### Findings

1. **On TPOT, aggregated is never worse.** Aggregated TPOT stays at 17-22 ms (8B) and
   3.3-4.3 ms (1B) at its measured rates, the same as P/D's. The exception is 1B
   `prefill_heavy` at 22.4 req/s, where the median ITL reaches 35.8 ms. Prefill interference is
   too rare to move most requests' mean. So P/D can only lose on TTFT (its transfer) and on
   capacity (one decode GPU). It loses outright on 8B `prefill_heavy`, at TTFT ≤ 250-500 ms on
   8B `sharegpt`, and at TTFT ≤ 250 ms on 8B `decode_heavy`. Elsewhere both modes meet the SLO
   at every rate they share. The verdict is undetermined only because P/D was not run above its
   own probed capacity.
2. **On worst gap, aggregated has a floor that load cannot remove.** In the aggregated
   engines, every new request's prefill runs in the same step as the running decodes. Already
   at the lowest measured rate, where each engine sees 0.25-0.55 new requests per second, 24-51%
   of 8B ShareGPT requests have a gap above 50 ms. On `decode_heavy`, with 1,024 output tokens
   each, 97-99% have a gap above 25 ms (largest gaps per point 38-61 ms). P/D's decode GPU runs
   no prompt prefill, only the last prompt token, so its worst gaps stay at 23-43 ms (8B).
   This is the effect Phase 3 counted as "stalls", now expressed as lost goodput.
3. **The win depends on TTFT not being tight.** On 8B `sharegpt`, P/D's added transfer time
   (TTFT p50 163-203 ms vs 52-57 ms aggregated) makes it lose every cell with TTFT ≤ 250 ms
   and win only at 0.5 s and above. On `decode_heavy`, P/D's own worst gap rises to 26-27 ms
   above about 0.56 req/s, so its 25 ms win holds only at low load.
4. **`prefill_heavy` (8B): neither configuration gets there.** Aggregated has about 210 ms
   stalls in 23% of requests at its lowest rate, so it misses any worst-gap SLO up to 200 ms.
   1P1D's transfer makes TTFT 1.9-6.0 s (p50). The 4 "undetermined" cells (TTFT ≤ 5 s) are
   where 1P1D crosses 90% near its lowest rate, 0.35 req/s. On TPOT, aggregated wins 16 of 20
   cells, and the other 4 (TTFT ≤ 250 ms) are "none".
5. **1B: the absolute grid is too loose to separate the modes.** The 1B's latencies are a
   fraction of every absolute SLO except TTFT ≤ 250 ms with long prompts, so both modes meet
   most SLOs at every measured rate. On `sharegpt` and `decode_heavy`, all absolute cells but
   one are undetermined (P/D `>=` its highest rate, aggregated `>=` its own). On the scaled grid,
   aggregated wins every cell that has a winner: P/D's added TTFT is several times the 1B's
   14-18 ms unloaded TTFT. One case is close: on `prefill_heavy` with worst gap ≤ 25 ms,
   aggregated is at 55% even at 5.6 req/s. 1P1D meets that SLO up to 1.4-1.6 req/s (TTFT ≥ 2 s),
   but its measured rates are too low to decide.

### Transport or GPU allocation?

The two causes separate cleanly by workload on this data:

- **Transport** decides `prefill_heavy` (capacity and TTFT both set by the 400 MB/s link, Phase
  3) and the tight-TTFT cells of `sharegpt` and `decode_heavy` (8B TTFT p50 110-150 ms above
  aggregated).
- **GPU allocation** decides the capacity of `sharegpt` and `decode_heavy`: one GPU does all
  decoding, and for the 8B its KV cache fills. In return, decode is isolated from prefills,
  and that isolation is the only thing that wins goodput here.

## Predictions for Phases 5 and 6

These predictions are written before either session and will be compared with the
measurements. They are hypotheses from the Phase 3 cost model, not results. The Phase 5
predictions are scored in [`phase5_results.md`](phase5_results.md).

### Capacity model, calibrated on Phase 3

P/D capacity = min(prefill capacity × prefill GPUs, decode capacity × decode GPUs,
effective link bandwidth / KV bytes per request).

| Term | 1B | 8B | Source and confidence |
| --- | --- | --- | --- |
| KV bytes per request: `prefill_heavy` / `sharegpt` / `decode_heavy` | 134 / 8 / 8.4 MB | 537 / 34 / 33.6 MB | NIXL byte counters per transfer; exact |
| Effective link at saturation, GPU-staged | 361 MB/s (0.90 x fit) | 374 MB/s (0.94 x fit) | probe capacity x bytes; reproduces Phase 3's `prefill_heavy` capacity by construction |
| Prefill per GPU, 4,096-token prompts | 15.2 req/s (66 ms) | 2.5 req/s (400 ms) | single-request KV probe; under load assumed equal (compute-bound); **not measured** under load |
| Prefill per GPU, 256-token prompts | 137 req/s | 37 req/s | KV probe; not a limit here |
| Decode per GPU, `decode_heavy` | ≥ 9.9 req/s | 1.07-1.13 req/s | 8B: KV-cache-bound (28,352 tokens / 1,280 per request = 22 requests, each about 20.5 s, gives 1.07; probe 1.13, KV 89-100% full). 1B: sustained 9.86 at 10.6 offered; limit unknown |
| Decode per GPU, `sharegpt` | ≥ 16.1 req/s | ≥ 2.9 req/s | sustained throughput at the highest P/D rate; the probe is not a capacity (see Method); limit unknown |

### Phase 5 (2x RTX 4090, 1P1D vs DP2, faster intra-node transport)

Let B be the verified KV bandwidth of the fastest transport; its value is what 5a/5b measure.

- **P5.1 Repeatability (T0):** the TCP link reproduces 396-400 MB/s within ±5% on a new pod,
  and 8B 1P1D `prefill_heavy` capacity 0.70 req/s within ±10%.
- **P5.2 `prefill_heavy` capacity:** 1P1D capacity ≈ min(prefill, 0.92 B / KV bytes). The link
  stops limiting at B ≈ 1.46 GB/s for the 8B and 2.2 GB/s for the 1B. Above that, P/D is
  prefill-bound at about 2.5 req/s (8B, 79% of DP2's 3.18) and about 15 req/s (1B, 68% of
  22.4), so **it still loses raw throughput** whatever the transport. At B = 1 GB/s: 1.7 req/s
  (8B), 6.9 (1B).
- **P5.3 `prefill_heavy` TTFT:** about prefill time + KV bytes / B + one prefill queue. 8B at
  0.796 req/s: p50 about 0.65 s at B = 3 GB/s and about 0.5 s at 10 GB/s, versus 0.43 s
  aggregated and 6.0 s in Phase 3. It approaches DP2's TTFT but stays above it, because one GPU
  does all prefills and the transfer adds time.
- **P5.4 `sharegpt` and `decode_heavy`:** the 8B 1P1D capacity changes by less than 10%
  (decode-bound; the link carried at most 25% of its capacity on these workloads in Phase 3).
  TTFT p50 drops by about the transfer time, including its queueing: 8B from 163-203 ms toward
  70-100 ms, 1B from 50-126 ms toward 25-50 ms. Aggregated is at 52-78 ms and 14-25 ms. The
  remainder is the extra proxy hop and the decode-side request. Open question, low confidence:
  the 1B P/D decode instance queued
  requests at its probes while its KV cache was only 3-13% full. If per-transfer overhead
  limits it, a faster transport would raise its capacity too.
- **P5.5 Goodput maps, the test of "transport vs allocation":**
  - On TPOT, aggregated still wins 8B `prefill_heavy` at every TTFT SLO above 0.25 s (one
    prefill GPU against two). The tight-TTFT cells that P/D loses now turn into ties or
    undetermined: TTFT ≤ 250-500 ms on 8B `sharegpt`, TTFT ≤ 250 ms on `decode_heavy`.
    **P/D wins no TPOT cell.**
  - On worst gap, P/D keeps its 8B `sharegpt` and `decode_heavy` wins, and on `sharegpt` they
    extend to TTFT ≤ 250 ms. **New:** 8B `prefill_heavy` turns from "none" into P/D wins for
    worst gap ≤ 25-200 ms at TTFT ≥ 1 s. Aggregated stays below 0.796 req/s (its stalls).
    P/D's 90% rate is roughly 1.0-1.2 req/s at TTFT ≤ 1 s and 1.7-2.0 at TTFT ≤ 2 s. These
    figures assume a single queue served in 0.4 s at the prefill GPU, a rough hypothesis. 1B
    `prefill_heavy` with worst gap ≤ 25 ms becomes a P/D win if P/D's 90% rate exceeds 5.6
    req/s, which P5.2 makes likely.
  - If instead faster transport made P/D win or tie most TPOT cells at P/D's full capacity,
    the Phase 3 losses would be transport-only. This model predicts they are not.
- **P5.6 Host-staged KV:** if `UCX_TLS=sm,cuda_copy` (T3) keeps the host-to-device copy inside
  the decode engine's step, the 195-675 ms decode stalls of Phase 3 remain whatever the wire
  speed. Then T3 does not win worst-gap SLOs, even with a higher capacity.

### Phase 6 (4x RTX 4090, 8B `decode_heavy`, 1P3D vs DP4)

These are scaled from Phase 3 by load per engine, assuming balanced load (vLLM's DP balancing,
the proxy's round-robin) and no cross-socket penalty. DP4 at rate r behaves like DP2 at r/2.
1P3D's decoders at rate r behave like 1P1D at r/3. 1P3D's single prefill GPU and link see the
full rate. At 3.4 req/s that is 9% of one prefill GPU and 31% of the TCP link, so neither
limits.

- **P6.1 Capacity:** DP4 about 4.1 req/s (2 x 2.03). 1P3D about 3.2-3.4 req/s (3 x the
  KV-cache-bound 1.07-1.13), so **1P3D reaches 79-84% of DP4**.
- **P6.2 Latency at load:** at its top rates 1P3D has ITL p99 about 22-23 ms, versus 38-41 ms
  for DP4. TTFT with TCP is about 190-200 ms p50, versus 70-78 ms for DP4. With Phase 5's
  fastest transport, 1P3D's TTFT is within about 30 ms of DP4's.
- **P6.3 Goodput, refining the plan's "wins only for gap SLOs below about 35 ms":**
  - **TPOT, any SLO:** DP4 wins (its 90% rate is ≥ 4.1 req/s, above 1P3D's capacity).
  - **Worst gap ≤ 25 ms:** 1P3D wins at low load, with a 90% rate of about 1.6-1.7 req/s
    (3 x 0.535-0.559), against DP4 below 1.02 (2 x <0.508).
  - **Worst gap from about 27 to about 35 ms:** 1P3D wins by the widest margin. Its largest
    gaps (27 ms) fit, so it holds 90% up to its capacity of about 3.4 req/s. DP4 stays below
    about 1 req/s: DP2 misses the scaled cell "2 x unloaded ITL = 34.7 ms" even at 0.508
    req/s. **Between about 35 and 50 ms** the outcome depends on the exact threshold, because
    aggregated decode's largest gaps from arriving prefills are 37-42 ms (61 ms at DP2's top
    rate).
  - **Worst gap ≥ 50 ms:** DP4 wins, narrowly at 50 ms (about 3.9 req/s against ≤ 3.4) and
    clearly at 100-200 ms (≥ 4.1).
  - **TTFT ≤ 250 ms:** with TCP, 1P3D's TTFT p90 crosses 250 ms at a low rate. 1P1D's 90% rate
    at this SLO was 0.535 req/s, so about 1.6 req/s for 1P3D, lower if the shared link queues.
    With a fast transport this limit goes away.
- **P6.4 Balance:** round-robin over 3 decoders with identical requests keeps per-decoder
  request counts within ±1 and peak KV usage within a few percent of each other.
- **P6.5 `sharegpt` (secondary):** no capacity verdict is predicted, because Phase 3 gives only
  lower bounds for both modes. On worst gap ≤ 50 ms, 1P3D wins by the same mechanism as in
  Phase 4. DP4 is below about 2.2 req/s (2 x <1.11). 1P3D's 90% rate should be several times
  higher, limited by its decode GPUs, or by the TCP link near 10-11 req/s at 34 MB per request.

## Limitations

- **Partial rate overlap.** P/D was swept only up to about its own probed capacity, and
  aggregated only from 25% of its capacity. Many cells are "undetermined" because one interval
  is open-ended, not because the modes perform alike. Shared-rate rows in `goodput.csv` are the
  direct comparison.
- **Linear interpolation between 3-4 points.** The crossing on 8B `decode_heavy` at 25 ms is a
  cliff: 100% at 0.508 req/s, 0% at 1.02. The interpolated 0.56 req/s is only a rough estimate.
- **One 60 s run per point, 40-600 requests.** The attainment of a 40-request point has a
  standard error of about 5 percentage points near 90%. Phase 5's repeats give the variance.
- **Offline scoring, no admission control.** Goodput is counted on the traffic the engines
  accepted; a real system would shed or reroute requests that will miss.
- **The worst-gap SLO is strict by design.** It counts a request as failed for a single slow
  gap among up to 1,024. Whether a 25-50 ms worst-gap target is realistic depends on the
  application (it matters for streaming speech or real-time agents, less for chat). TPOT is
  the conventional criterion, and on TPOT P/D does not win.

## Reproduce

```bash
source /mnt/d/36_portfolio/venvs/disaggregated_llm_inference_venv/bin/activate
cd /mnt/d/36_portfolio/disaggregated-llm-inference
# runs/ is git-ignored; restore from the archive if needed:
#   tar -xzf runs/phase3-20261218T232403Z.tar.gz -C runs
pdcluster-bench goodput runs/phase3-20261218T232403Z --out results/phase4 \
    > results/phase4/goodput.txt
VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.bench goodput-plot results/phase4
```

`goodput` runs in the local venv in about 15 s. `goodput-plot` needs matplotlib, so it runs in
vLLM's CPU image like the other plots. `--curve-slo TTFT_S,GAP_MS` (repeatable) picks the
attainment curves (default `0.5,25`, `1,50`, `5,200`).

## Artifact index (`results/phase4/`)

| File | Content |
| --- | --- |
| `goodput.txt` | Console output: verdict counts per model, workload, grid and criterion; every SLO a P/D configuration wins |
| `goodput.csv` | One row per sweep point x SLO (51 x 45 = 2,295): attainment on TTFT alone, TPOT and worst gap; goodput |
| `max_rate.csv` | One row per configuration x workload x SLO (630): measured rates, 90%-attainment rate and status per criterion, the winner |
| `slo_map_<model>_{absolute,scaled}.png` | Which configuration certainly sustains the highest rate, per SLO cell |
| `attainment_<model>.png` | Attainment against offered rate for three SLOs, both criteria |
