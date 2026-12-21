# Interview guide: When does prefill/decode disaggregation pay off?

For ML Inference Engineer, ML Infrastructure Engineer, and ML Systems Engineer interviews.

**The project in one sentence:** I built an experiment harness around vLLM and NIXL to
find out when running prompt processing and token generation on different GPUs makes
serving better, compared with using the same GPUs as full-model replicas.

**The answer:** On the tested RTX 4090 pods, aggregation was the better default for
throughput and time to first token. Splitting prefill and decode (P/D) reduced some user-visible
streaming stalls, but the KV cache handoff and dedicating GPUs to one role outweighed that
benefit for most tested latency targets.

- If you have **two minutes**, start with the [revision sheet](#quick-pre-interview-revision).
- If asked to **walk through the project**, use the [five-minute script](#five-minute-project-walkthrough).
- If asked to **defend the result**, start with [how the experiment works](#how-the-experiment-works)
  and [the three bottleneck stories](#three-bottleneck-stories).
- To practice follow-ups, go to [interview questions and answer cues](#interview-questions-and-answer-cues).

## What I built and why

Long prompts can interrupt token generation when both share one serving engine. Splitting
the work onto separate GPUs can isolate the decoder. But the decoder still needs the
prompt's attention state, and a dedicated prefill GPU cannot also serve as a decoder. I
wanted to measure **which cost dominates under which traffic**, not just demonstrate that
two processes can exchange a cache.

The comparison was **two GPUs vs two GPUs** for Llama 3.2 1B and Llama 3.1 8B Instruct,
then **four vs four** for the 8B. `DP2` and `DP4` mean two or four aggregated replicas.
`1P1D` and `1P3D` mean one prefill worker plus one or three decode workers. Each worker
held a full model replica; there was no tensor parallelism. All measured hardware
comparisons were single-host RunPod Secure Cloud sessions on 24 GB RTX 4090s.

| What the project built | What it reused |
| --- | --- |
| Declarative topologies, launch and health checks, session scripts, cost controls | Pinned vLLM 0.35.0 GPU image; vLLM's model execution, scheduling, and OpenAI-compatible endpoints |
| A local mock of the serving and KV protocol for end-to-end harness tests | vLLM's unchanged reference round-robin proxy and `NixlConnector`; NIXL 1.5.2 with the UCX backend |
| A KV transfer probe, UCX path verification, and per-engine metric summaries | `vllm bench serve` for traffic and client latency, Prometheus for server metrics |
| Offline SLO scoring, comparisons, and repeatability analysis | The engine's measurements and the client's per-request results; no custom scheduler or load generator |

This separation matters in interviews: **the contribution was making the comparison
reproducible and explainable**, not implementing a new inference engine, transport, or
production router. The recorded GPU rental was **$14.79** against a **$100** budget.

## Trace one request from client to GPU and back

In the **aggregated** baseline, vLLM chooses a data-parallel replica. That replica
tokenizes the prompt, runs prefill, retains the KV blocks in its own GPU memory, and
generates the response. A busy scheduler can put chunks of new prefills alongside
existing decodes; the active decodes then have to wait for that step to finish.

In the **disaggregated** setup the HTTP control path and the KV data path are separate:

```mermaid
sequenceDiagram
    participant C as Client
    participant R as vLLM reference proxy
    participant P as Prefill engine
    participant D as Decode engine
    C->>R: Streaming completion request
    R->>P: Non-streaming prefill request (max_tokens=1)
    Note over P: Process full prompt and retain KV blocks
    P-->>R: Response with KV transfer metadata
    R->>D: Original generation request + KV metadata
    D->>P: NIXL READ using the UCX backend
    P-->>D: KV cache blocks (data path)
    Note over D: Use received KV and extend it during generation
    D-->>R: Stream generated output
    R-->>C: Relay the stream
```

1. The proxy rewrites the **prefill-side copy** of the request to ask for one output
   token and indicate remote decode. That limit does not truncate the prompt or the
   user's requested output; it lets the prefill engine fill the cache without serving
   the full continuation. The proxy consumes that response; it does not stream it to
   the user.
2. The prefill result carries metadata such as remote block identifiers and engine
   information. The proxy forwards it with the original generation request to the
   next decoder in its round-robin pool. It does **not** serialize KV tensors into JSON.
3. The decode-side connector arranges the READ into the destination cache. The source
   must keep the referenced blocks valid until the transfer is finished or the lease
   is cleaned up. The connector coordinates the handoff; NIXL handles the transfer
   through UCX. The TCP READ in this project was implemented in software by UCX, not
   a hardware RDMA read. “GPU-staged” describes the KV buffer placement, not a direct
   GPU-to-GPU link.
4. Decode can continue once it has the necessary KV. Its stream is relayed via the
   proxy. From the client's point of view, work before the first returned token can
   include proxy hops, prefill queue and compute, KV handoff and decoder wait/compute.
   The KV probe measures the transfer separately from total time to first token.

**Whiteboard check:** draw separate arrows for HTTP metadata and KV payload. If the
payload arrow goes through the proxy, the diagram is wrong for this implementation.

## Technical concepts to explain without jargon

| Concept | Intuition | Why it mattered here |
| --- | --- | --- |
| **Prefill vs decode** | Prefill handles many known prompt positions in parallel. Decode generates one new token per sequence per step and repeats. | Prefill often makes better use of compute; decode often pays to read weights and growing attention state from memory. Neither regime is always bound by one resource. Long prefill chunks can delay a decode step when the two share a scheduler. |
| **KV cache** | Attention queries for a new token need keys and values from prior positions. Cache those projections so prior tokens need not be recomputed at every step. | Faster autoregressive decoding trades for memory use that grows with context and concurrent sequences. Across P/D workers this state must move; the model weights do not move per request. |
| **Paged KV vs prefix caching** | Paged KV maps logical token positions to fixed-size blocks. Prefix caching reuses blocks from a matching prefix across requests. | The observed allocation unit was 64 tokens; packing saves waste but the last block can be partly empty. The sweeps reset prefix caches between points so prompts reused across rate points would not make later points artificially cheap. |
| **Continuous batching vs chunked prefill** | Continuous batching adds/removes requests at iteration boundaries instead of waiting for an entire batch to finish. Chunking spreads long prompt computation across steps. | The aggregated engine can mix prefill chunks and decodes efficiently overall, but individual decode intervals can stretch. P/D changes who shares each engine, not the transformer math. |
| **DP vs TP vs P/D** | Data parallelism replicates the whole model for different requests. Tensor parallelism shards a model operation across GPUs. P/D partitions request stages. | DP is the right baseline here: each model fit on one GPU. TP communication or heterogeneous accelerators would introduce a different question; neither was measured. |
| **Preemption** | If there is not room to keep all active KV, the engine can interrupt a request, reclaim blocks, and have it do extra work when it resumes. | Full caches and burst preemptions indicate memory pressure. A probe that triggers repeated preemptions is not a clean measure of sustainable service rate. |
| **Throughput vs goodput** | Throughput counts completed work. Goodput counts only work that meets a service target. | A topology can finish more requests yet be worse for a user-facing worst-gap objective. The analysis reports both attainment and SLO-meeting requests per second. |

### Three calculations worth practicing

**1. How many bytes move?** For an unsharded model, each token stores
`2 × layers × KV heads × head dimension × bytes per element`; the first `2` is K and V.
Use **KV heads**, not query heads (grouped-query attention can have fewer KV heads).
With BF16 the last factor is 2 bytes. The 8B stores `2 × 32 × 8 × 128 × 2 = 131,072 B`,
or **128 KiB/token**. The 1B stores **32 KiB/token** (`2 × 16 × 8 × 64 × 2`).

- Round token count up to a 64-token block for the transfer accounting: a 100-token 8B
  prompt uses two blocks, **16 MiB**, not 12.5 MiB. A 256-token prompt uses **32 MiB**;
  4,096 tokens use **512 MiB** (about **537 MB**). MiB is binary; the bandwidth in MB/s
  is decimal.
- Phase 6's **3,556,769,792 bytes per engine** is 424 blocks or **27,136 tokens**. A fully
  grown 256-input / 1,024-output request is roughly 1,280 cache tokens, so about **21**
  such sequences would fill one cache in an idealized calculation. This is not a
  concurrency limit for mixed lengths, and requests grow during generation.

**2. What does the link predict?** Fit isolated `transfer time ≈ fixed overhead + bytes/B`.
At **689 MB/s**, `537 MB / 689 MB/s ≈ 0.78 s`, matching the measured transfer. At offered
**0.796 req/s**, that workload asks the link to move about **427 MB/s** of KV even before
overhead, more than the earlier **396 MB/s** fit. This makes queueing in Phase 3 plausible.
With a 92% usable-bandwidth factor calibrated on Phase 3, the Phase 5 model predicts
`0.92 × 689 / 537 ≈ 1.18 req/s` for this 8B workload; measured burst throughput was **1.07**.
The 92% factor is empirical, not a property of TCP.

**3. Why can TPOT hide a stall?** Suppose ten output tokens have eight post-first-token
gaps of 20 ms and one of 100 ms. Average time per output token after the first is
`(8 × 20 + 100) / 9 ≈ 29 ms`, while the worst gap is **100 ms**. A 30 ms TPOT target passes
and a 50 ms worst-gap target fails. This is an illustration, not a benchmark sample.
Real streams can put several tokens in one chunk, so TPOT divides by **output tokens
minus one**, not necessarily by the number of observed chunks.

## How the experiment works

### The phase sequence: each one answers a different question

| Phase | Question and what it tested | Result or decision |
| --- | --- | --- |
| **1. Hardware smoke test** | Can the pinned stack load the model and complete a true cross-process KV handoff on one host? Ran upstream CPU/GPU NIXL transport checks and eager-mode 1B smoke comparisons. | TCP READ verified; four prompts completed and matched the reference per staging variant. Enough for connectivity, not enough to claim general output equivalence or bandwidth. |
| **2. Local measurement harness** | Can I launch the system, exercise the request path, and produce useful measurements before renting GPUs? Used CPU mock P/D and aggregated targets. | Validated orchestration, metrics, and artifact capture, with Prometheus and vLLM's Grafana dashboard for live inspection. Mock latency is synthetic, not a vLLM speed result. |
| **3. First controlled comparison** | Which workloads expose handoff cost and decode isolation? Compared DP2 vs 1P1D for both models, with GPU KV and a host-staging variant. | Fit transfer time vs bytes, measured sweeps and stalls, and found greedy mismatches that needed a control experiment. |
| **4. Goodput analysis** | Do conclusions change under joint first-token and streaming targets? Re-scored Phase 3 offline. | Found worst-gap exceptions to DP's wins; wrote Phase 5/6 predictions before measuring. No new GPU experiment. |
| **5. Transport and correctness controls** | Is TCP the actual path? Can faster transfer change the conclusion? Why do greedy outputs diverge? | Checked peer access, raw copy ceilings and five transport/thread settings; reran both models on verified T0 TCP; ran output controls and repeated selected sweep points. The larger P/D decode cache became a discovered confound. |
| **6. Equal-cache four-GPU test** | Does three-way decode close the gap to DP4? | Pinned cache bytes, checked per-engine balance, used larger probes and reran cleanly after a host reboot. Measured better token-gap tails at load but lower burst throughput and worse TTFT. |
| **7. Synthesis** | What can we defend from the actual data? | Combined the preceding evidence and built reproducible comparison figures from the saved data. No new rental. |

### Workloads, controls, and measurement

- **Workload separation:** prefill-heavy has **4,096 input / 64 output** tokens;
  decode-heavy has **256 / 1,024**; both synthetic workloads use fixed output lengths.
  ShareGPT varies prompt and output lengths and stops at EOS (end of sequence). Both models ran
  in the two-GPU comparisons; four-GPU results cover only 8B decode-heavy and ShareGPT.
- **Comparable targets:** same GPU count and model, same precision and engine arguments
  within a comparison, same offered rate where possible. Performance runs used BF16
  weights and KV, CUDA graphs and `torch.compile`, with a maximum model context of 8,192
  tokens. Phase 1 smoke checks were eager. Phase 6 explicitly pinned cache bytes on both
  topologies; do not imply that earlier automatic cache allocation was matched.
- **Load:** `vllm bench serve` generated Poisson arrivals. Warm up each workload,
  reset prefix caches, sweep offered rates planned from burst probes, and cap
  over-limit P/D rates to avoid huge queues. Points target ~60 s of arrivals, subject
  to a request-count cap. A rate is **offered** arrivals/s; achieved throughput
  is completions divided by elapsed benchmark time, including drain.
- **Burst vs steady state:** a `rate=inf` probe sends one finite batch (64 in Phases
  3 and 5, 256 in Phase 6). Several earlier DP2 probes never queued; they under-exercised
  capacity. All four Phase 6 topology/workload probes had visible queueing, but the
  decode-heavy bursts also preempted; that burst result is not sustained throughput.
- **Client and server evidence:** client measures TTFT, TPOT, inter-token latency
  (ITL), end-to-end latency and throughput. Server metrics give completed requests,
  waiting/running counts, KV use, preemptions, and NIXL bytes and timings. Counter and
  histogram deltas isolate each run; sampled gauges may miss short peaks. UCX protocol
  tables identify the actual data path rather than just the requested configuration.
- **Isolate one request:** vary prompt length (64 to 8,000 tokens, eight lengths,
  five repeats), collect bytes and transfer latency, compare against prefill compute.
  Under load, use per-point client timings and per-engine metrics to see competition
  and queueing. Do not equate an isolated fit, an individual transfer histogram, and
  aggregate bytes divided by benchmark wall time.

### Explain the SLO scorer

**TTFT** is client latency to the first token. **TPOT** is `(end-to-end − TTFT) /
(output tokens − 1)` for multi-token requests. **ITL p99** summarizes all observed
client inter-token gaps; **worst gap** takes the maximum per request before scoring.
One sporadic pause can hit many requests but represent a tiny fraction of all gaps.

For each offered rate, the service-level objective (SLO) requires **both** a TTFT and
a token-timing threshold. Attainment is the share of requests satisfying both (failures
never qualify); goodput is qualifying requests divided by elapsed time. The comparison asks for the **offered
rate at 90% attainment**, not for 90% of maximum throughput. There were 20 absolute
threshold pairs (five TTFT limits × four token limits) and 25 scaled pairs based on
the lowest-rate aggregated point, each scored by TPOT and by worst gap. A scaled
threshold can differ between hosts.

If a crossing is bracketed, interpolate the **first** drop below 90%. If not, report
`≥ highest tested rate` or `< lowest tested rate` rather than extrapolating. The
scorer calls a winner only when the estimated intervals separate. This is a grid
summary, not a confidence interval or a production admission policy. If attainment
recovers at a higher tested rate, flag it as non-monotonic; an earlier miss still
controls the reported crossing.

## Three bottleneck stories

Use the pattern **measurement → explanation → alternate explanation or next check**.
Here, **measured** means directly observed in this setup; **inference** means several
measurements support a mechanism but do not isolate it; **hypothesis** means a
plausible cause or prediction that would need a further experiment.

### 1. Long prompts: transfer and queueing

**Measured:** for GPU-staged 8B KV over the same UCX TCP path, isolated fitted speeds
were **396, 689, and 335 MB/s** in Phases 3, 5, and 6 respectively. A 4,096-token prompt
took **1,347 / 780 / 1,615 ms** to transfer, while local prefill was about **400 ms**.
Across the isolated probes, the added client TTFT exceeded the prefill compute moved
off the decode GPU at every tested length. Do not overstate this as “every transfer
alone was slower than compute”: the Phase 5 64-token transfer took about 13 ms versus
20 ms compute, but added TTFT was 35 ms.

At **0.796 offered req/s** on the 8B prefill-heavy workload, median 1P1D TTFT fell
from **6.04 s to 1.67 s** between Phases 3 and 5; Phase 5 DP2 was about **0.42 s**.
The 8B 1P1D burst went from **0.697 to 1.072 req/s**; 1B went from **2.69 to 4.71**.
DP2's prefill-heavy references were **3.18** and **22.4 req/s**, respectively.

**Inference:** the long-prompt path is link-limited on these pods. Moving half a GiB
per 8B request is enough to account for the observed throughput. The matched-load
TTFT gain is larger than the isolated transfer-time gain because the slower run
queued. This is stronger evidence than “the GPU looked idle.” **Hypothesis:** CPU-side
software READ overhead contributed to the link difference. The fast pod was a Ryzen
9 7950X, the slow Phase 6 pod an EPYC 7452, but host topology and contention were not
controlled; the CPU was not varied independently.

### 2. Long generations: decoder count and KV pressure

**Measured:** in Phase 6, 8B decode-heavy burst throughput was **4.52 req/s for DP4
vs 3.03 for 1P3D** (67%). At the same **3.39 offered req/s**, median TTFT was **77 vs
241 ms**, but ITL p99 was **38.7 vs 25.2 ms** respectively. That comparison holds
overall offered load fixed; it answers what a user would see.

For a *mechanism* check, compare **the same offered load per decoding GPU**: DP4 at
4.52 total and 1P3D at 3.39 total both average 1.13 offered req/s per decoder.
Their KV peaks were **80–84% and 83–85%**, with no preemption at those sweep points.
The dedicated prefill GPU averaged **10% utilization** over the P/D topology window
(including both workloads and bring-up), compared with **64–68%** on the decoders.
Round-robin kept equal-size decoder request counts within one; the cache peaks were
within 1–2 points on decode-heavy traffic.

**Inference:** three decoding GPUs with similar usable KV per GPU should provide
roughly **3/4** of four-GPU capacity when decode dominates. That is not a measured
75% steady-state ceiling. The burst overfilled KV and caused more preemptions per
decoder in 1P3D. A faster link may lower TTFT but cannot restore the fourth decoder.
For long generations, memory and scheduling are more useful clues than comparing
the TCP bandwidth figures across pods.

### 3. Mixed chat: likely shared handoff bottleneck

**Measured:** Phase 6 ShareGPT burst throughput was **15.83 req/s for DP4 vs 6.30 for
1P3D** (40%). P/D prefill peaked at **189 waiting requests and 100% KV**, while the
decoder caches peaked at **62%**. When the sweep rate grew from **3.15 to 6.30 req/s**,
mean KV transfer duration grew from **176 to 326 ms** with roughly **31–33 MB** per
request. P/D still had smoother streams when TTFT was allowed to be loose.

**Inference:** the shared KV handoff is a likely limiter, not decoder KV capacity
alone. The burst moved 8.31 GB in 40.65 s, about **204 MB/s across the benchmark**.
That denominator includes queueing and drain, so dividing 204 MB/s by bytes per
request mostly restates achieved throughput; it does not independently prove a
200 MB/s link ceiling. To isolate the cause, hold the host and model fixed, vary
transfer concurrency and transport, and distinguish prefill compute queues from
pending outbound transfers.

### What the user actually sees

In Phase 3, **23–97%** of requests on the aggregated 8B prefill-heavy sweeps saw a
gap over 100 ms. No gap exceeded 50 ms among roughly **2.5 million** measured gaps in
the two models' GPU-staged P/D sweeps, **over their own tested rates**. The aggregated
gap sizes are consistent with chunked-prefill interference, not a traced proof of
the exact work in each step. Phase 6 also showed P/D is not stall-proof: at 3.03
offered req/s, **40 requests** got 51–62 ms gaps in about 10 ms across all three
decoders. Source unknown. For a 1 s TTFT / 50 ms gap target, it met the SLO for **78%**
at that point, then **100%** at 3.39. The conservative first crossing was about
2.61 req/s, not a universal service limit.

| Goodput scoring | P/D wins | Aggregated wins | Undetermined | Neither at tested rates |
| --- | ---: | ---: | ---: | ---: |
| Phase 4 on Phase 3 data: 540 cells | 20 | 236 | 159 | 125 |
| Phase 5 rerun: 540 cells | 37 | 225 | 154 | 124 |
| Phase 6 (fewer models/workloads): 180 cells | 5 | 77 | 58 | 40 |

**All P/D wins were worst-gap wins; none were TPOT wins.** One concrete 1P3D win was
ShareGPT at **TTFT ≤ 1 s and worst gap ≤ 50 ms**: 1P3D qualified at **≥6.30 offered
req/s**, while DP4 missed at its lowest tested rate, so its limit is reported as
**<3.96**. That is why 1P3D can win a goodput cell even though DP4 completed far more
requests in the burst. Do not infer the result for all SLOs from that one cell.

## Decisions, failures, and what they taught

| Decision or unsuccessful approach | What happened | How to defend it |
| --- | --- | --- |
| **GPU vs host KV staging** | In Phase 3, host staging raised the fitted TCP speed from **396–400 to 595–645 MB/s** and lifted prefill-heavy throughput by **35–52%**, but added GPU↔host copies. In 8B sweeps, **33–48%** of requests saw a gap over 100 ms; the largest was **675 ms**. | It was a trade-off, not a failed transfer. Extra copies largely erased the isolated TTFT gain and reintroduced stalls. Faster payload movement alone is the wrong optimization target. |
| **T0 vs T1 vs T2 transport** | Phase 5 8B: `tcp/eth0` **689 MB/s**; loopback **686**; allowing all transports selected TCP again (**691**), not `cuda_ipc`. Peer-access checks were false. Raw GPU-to-GPU copies were **~12 GB/s** and host↔GPU **~13 GB/s**. | The raw copy ceiling is not application bandwidth. Verify the actual protocol under the workload. T0 was the fastest intended path verified within the noise; loopback and unrestricted settings did not demonstrate a faster path. |
| **Shared memory and more threads** | T3 (`sm,cuda_copy`, host buffers) could not start a usable UCX endpoint; it reported “Destination is unreachable.” T4's eight NIXL threads gave **664 MB/s**, not a gain over four. | Never describe T3 as a slower measurement; there is no measurement. The result only rules out that configuration on that setup, not every shared-memory design. |
| **Pin the cache instead of assuming same effective capacity** | Phase 5 observed the 8B P/D decoder change from **28,352 to 32,896 tokens** across launch states. Its decode-heavy burst was **21%** faster than Phase 3, confounding any transport explanation. Phase 6 pinned **27,136** on all engines. | Same flags or GPU type do not guarantee the same scheduler resource budget. Record actual allocations and pin them when measuring topology effects. |
| **Keep the reference balancers** | The P/D proxy used round-robin; the aggregated baseline used vLLM's own DP load balancer. Counts were even for homogeneous decode-heavy work, but equal counts do not guarantee equal work for variable-length ShareGPT. | Compare practical baselines on equal GPU count and inspect per-engine load. A custom router would add another variable; it was not developed here. |
| **Recover from operational failure** | UCX C-library output was truncated or missing in some Phase 5 1B variant logs. The launcher was changed to line-buffer output and fail health wait early if a process exited. A Phase 6 host reboot changed the driver, so the primary run was restarted cleanly instead of mixing runs. | Mark a path as unverified when its logs are missing, even if the transfer completed. Save preflight and logs, resume completed checks safely, and pull evidence before terminating a short-lived GPU host. |

### The correctness investigation, in interview order

1. **Observation:** Phase 3 greedy matches were only **14/32 (1B) and 16/32 (8B)**;
   the four-prompt Phase 1 smoke match did not establish general equivalence.
2. **Remove the suspected component:** compare aggregated replicas and aggregated
   idle vs loaded conditions. They diverged too, without any KV transfer. P/D
   eager vs eager aggregated still diverged, so it was not specific to compilation.
3. **Inspect the first divergence:** differences after the first token flip are not
   independent (the contexts have changed). At the first flip, top-two margins were
   at most **0.188 nats**, and **102 of 107** divergences chose the reference's
   runner-up. Different batch shapes can change kernel choice or floating-point
   reduction order; even with greedy decoding, tiny numerical changes can flip a
   near-tie argmax.
4. **Control:** enabling batch-invariant mode gave **32/32 exact matches** in both
   aggregated controls for both models. This supports batch-dependent numerics as
   the explanation. It is not a universal proof of P/D determinism or an output
   quality evaluation, and the invariant comparison did not cover all P/D paths.

### Overturned predictions and uncertainty

- **“TCP will reproduce at ~400 MB/s.”** It did not. The 8B reached 689 MB/s on the
  second performance host and 335 MB/s on the third. Report observed bandwidth with the
  host and path; do not treat it as a constant of the stack.
- **“Three decoders should get 79–84% of DP4 and win a 25 ms worst-gap target.”**
  Burst result: **67%**. Neither topology met the decode-heavy 25 ms target on
  the measured four-GPU grid; the two scaled 1P3D wins were at **34.84 ms** and looser
  TTFT. Phase 5 1P1D did meet 25 ms on selected points, but it was a different host
  and cache configuration. The reason for the cross-host pause shift was not isolated.
- **“A faster link improves prefill-heavy serving before it changes the decode
  allocation problem.”** Supported within this experiment: the Phase 5 link model
  predicted prefill-heavy burst throughput within about **9% (8B) and 2% (1B)** at
  measured speeds. The multi-GB/s regime was never tested.
- **What did repeat?** Four trials at selected Phase 5 points had low throughput
  and median TTFT variation (roughly **0–3% coefficient of variation**); one aggregated
  prefill-heavy p99 TTFT had **11.2% CV**. Phase 6's two trials at selected points had
  **0–0.2% throughput CV** and up to **5.5% p99 TTFT CV**. CV is standard deviation
  divided by mean, not a confidence bound. A few repeated points do not establish
  tail repeatability under all traffic or across hosts.

## Limitations and what I would do next

**What I would not claim:** that these results generalize to cross-host serving,
RDMA, NVLink, different GPU types, quantized KV, other model sizes or traffic, or
production routing. There were few hosts, no long soak test, only two models, different
balancers, partly non-overlapping rate grids, and most sweep points were short and
ran once. The inference about the Phase 5 CPU and the cause of the shared Phase 6
stall are not established. The online serving system was not evaluated with admission
control, production cache-hit ratios, or failure recovery during live traffic.

| If I had more time | Experiment and success criterion |
| --- | --- |
| **First, increase confidence cheaply** | Repeat the SLO crossings and matched-load Phase 6 points at longer durations in alternating topology order on the same host. Hold cache, driver, prompts, and warmup fixed. Report variation across runs and whether attainment remains ≥90% under sustained load; treat requests that share a stall as correlated. |
| **Separate link contention from compute** | Hold host, GPU assignments and cache fixed. Measure isolated and concurrent KV transfers (application bytes/s, transfer queue/wait, per-stage timing, CPU/NUMA placement). Trace prefill queue time, decode admission, and client gaps on a shared timeline. If throughput changes with link speed at the same work and allocation, that's stronger causal evidence. |
| **Evaluate a real faster data path** | On hardware that supports it, verify the path from protocol logs, then rerun the same workload matrix and inspect goodput per GPU and per dollar. For 8B, the long-prompt isolated compute/transfer parity estimate is about **1.24 GB/s** (1B: **1.83 GB/s**). At 3 GB/s, 512 MiB moves in **179 ms** before overhead, versus **780 ms** measured. Neither number guarantees a serving break-even. |
| **Then productionize if an SLO actually benefits** | First tune the aggregated scheduler's prefill chunk/token budget under the same SLO. If splitting still wins, compare round-robin against queue- and KV-aware routing on mixed lengths. Add backpressure at the constrained pool, clean up KV leases on cancellation/failure, and bound retries. Measure sustained goodput, rejected requests, recovery time, and user-visible stall share. None of these follow-up tests were run. |

**Design rule from the project:** choose the workload and SLO first. One useful
capacity model is `min(prefill pool rate, decode pool rate, usable bytes/s ÷ KV bytes per
request)`. For heterogeneous traffic, replace that last single-prompt value with a
workload-aware byte budget and check the tails. A bottleneck moving from link to
decode as bandwidth rises is expected, not a contradiction.

## Interview questions and answer cues

### Hiring manager questions

**What did you personally contribute?**\
“I built the reproducible harness: topology definitions, scripted local and GPU
sessions, metric collection, the KV probe and path checks, and offline goodput
analysis. I used the upstream serving engine, connector, transport, and proxy. The
result is a decision framework backed by measurements, not a new inference stack.”

**What was the business or user impact?**\
“This was a benchmark, not a deployed product impact claim. The user trade-off is
specific: on the measured four GPUs, at the same offered rate, split serving lowered
p99 token gaps from 38.7 to 25.2 ms but raised median first-token latency from 77 to
241 ms. If the product primarily values responsiveness and throughput, use DP. If
long pauses are unacceptable and TTFT can be looser, test the exact joint target.”

**What surprised you most?**\
“Enabling a faster transport wasn't the same as getting one. The unrestricted UCX
run still carried KV over TCP. It was more useful to verify the protocol tables and
measure effective throughput than to report the configuration or the raw PCIe copy rate.”

**Tell me about a mistake or a result you changed your mind about.**\
“I expected the same TCP settings to reproduce about 400 MB/s and expected 1P3D to
get close to DP4. They didn't. Cache provisioning was another hidden variable:
a 16% change in actual decoder KV budget coincided with a throughput increase.
I pinned the cache in Phase 6 and checked per-GPU load and preemptions instead of
explaining all changes with bandwidth.”

**How did you handle a tight budget and unreliable infrastructure?**\
“I rehearsed the full measurement path locally, used budget caps and short scripted
rental sessions, and pulled artifacts before terminating the pods. A reboot changed
the Phase 6 driver, so I restarted the comparison rather than mixing results.
The full project recorded $14.79 in GPU rental.”

**What would you ship, and what would you decline to build?**\
“Start with DP and dashboards for joint TTFT and worst-gap SLO attainment. Don't build
a custom router to compensate for a measured link or cache bottleneck. If a target
still demands decode isolation after tuning the baseline, verify the KV path and
benchmark the split under sustained load before shipping.”

### Technical follow-ups

**Why does decode need KV but not the prompt activations or weights from prefill?**\
Each next-token query attends to historical K/V. Given a compatible model and cache
layout plus the request/position metadata, the decoder has its own weights and can
continue using those cached projections. The handoff sends state for that request,
not the entire model or every intermediate activation.

**Is UCX TCP equivalent to GPUDirect RDMA because both buffers are on GPU?**\
No. UCX chose software-emulated READ over TCP; GPU buffers can require host staging
along that path. RDMA, GPU peer access, and NVLink are different capabilities.
Check the chosen protocol and device path; none of those faster paths was benchmarked.

**Why could host staging improve throughput and hurt the token stream?**\
It improved the transfer portion, but moving blocks between host memory and device
inside engine work introduced delays. A few late steps can hit all sequences batched
into them. In Phase 3 the wire estimate improved while the largest 8B gap reached
675 ms. That is the distinction between moving bytes and serving users.

**How do you know the link was important instead of a slower GPU?**\
Prefill compute for the long 8B prompts stayed roughly the same across hosts, while
link speed and prefill-heavy throughput changed together. Bytes per request times
throughput nearly accounted for the link usage, and the measured-bandwidth model
predicted the later throughput. This supports the bottleneck, not a claim that the
CPU or some particular network interface caused the link speed change.

**Why not just add more prefills or decoders?**\
Pick the constrained stage. More prefills can hurt when the transfer path is already
queued; more decoders cannot fix a shared link. For long generations, reserving one
GPU for prefill still leaves fewer decoding GPUs than DP with the same budget.
Check bytes/request, per-stage queues, decoder KV occupancy and preemptions before
choosing a ratio. Only 1P1D and 1P3D were compared here.

**How would you distinguish slow first token from slow generation in production?**\
Start with request traces and separate queue, prefill, KV handoff and decode-admission
time for TTFT. Then look at ITL distributions, per-request max gaps, decode batch size,
KV occupancy and preemptions. Use trace correlation to tell whether a pause spans one
decoder or a shared path. Don't add per-stage p99s to estimate end-to-end p99: they
can come from different requests. Low median TPOT can coexist with a genuine stall problem.

**What does a clean A/B test for P/D look like?**\
Same model, precision, prompts, offered load, GPU count, host and cache budget.
Warm up both, control prefix hits, verify the path actually used, sample stage
metrics, and repeat A/B in alternating order. Use burst probes to find rate ranges,
then sustained sweeps for the capacity and SLO conclusions. Record differences that
are intrinsic to the topologies, such as their balancers.

**Can you compare saturation p99 in one mode to unloaded p99 in the other?**\
Not as a claim about user experience at the same demand. Match offered load for
latency comparisons. Equal *per-decoder* load is a separate diagnostic for the
mechanism, and figures at unequal rates must be labeled as such. If a crossing is
outside the measured range, keep the bound instead of extrapolating.

**Why isn't 77 versus 5 the percentage of customers who prefer each topology?**\
The grid is analyst-chosen and its cells are correlated; nearby thresholds reuse
the same measured requests. Some are scaled to the host-specific baseline. Replace
counts across arbitrary cells with target-specific rates and actual traffic weights
for a product choice.

**Does lower p99 ITL prove the user-facing SLO wins?**\
No. p99 ITL weights observed gaps, but a worst-gap SLO first aggregates within each
request and then counts qualifying requests jointly with TTFT. A single shared
pause can hit enough requests to miss the worst-gap target while barely moving
the p99 across all gaps. Compute both from the same raw streams.

**Why was the 1B's transfer/recompute parity estimate higher than the 8B's?**\
The 1B moved fewer bytes per token, but it also prefills much faster. Parity is
`KV bytes divided by prefill time`, or `bytes/token × prefill tokens/s` at that length.
Bigger cache size alone doesn't tell you which model benefits from moving it.

**Why isn't greedy decoding deterministic here?**\
Greedy is deterministic given identical logits; different batching can change floating-
point computation enough to flip an argmax near a tie. The aggregated-only controls
removed the network from the reproduction. Batch-invariant kernels restored exact
matches in those controls, which is more informative than increasing smoke-test size alone.

**What happens if the decoder or client cancels after prefill?**\
The production concern is that the producer may hold blocks waiting on a consumer
that never completes. Use bounded leases, explicit cleanup on cancellation, and
idempotent retry or recomputation policy where supported. Monitor expired transfers
and waiting KV bytes. The project verified the happy path and recorded failure
counters; it did not build a production failover system.

**What would change your conclusion?**\
“A verified faster link plus sustained, replicated experiments showing that the
split meets my actual TTFT and worst-gap objectives at a better rate per GPU or per
dollar. I'd also compare against a well-tuned aggregated scheduler. A raw bandwidth
microbenchmark or one favorable short sweep would not be enough.”

## Five-minute project walkthrough

**0:00–0:40 — Motive.**\
“I wanted to know whether isolating decode is worth moving the KV cache. Long
prefills can interrupt token generation when they share an engine. But moving state
and dedicating GPUs could make serving worse. My goal was to identify when each
effect mattered on an equal GPU budget.”

**0:40–1:30 — Draw the system.**\
“DP replicas do prefill and decode locally. In the split setup, vLLM's reference
proxy asks the prefill worker to process the prompt, receives metadata, then sends
the generation request to a decoder. The decoder pulls the cache through
NIXL/UCX. The proxy doesn't carry the cache. I built the harness and analysis and
reused upstream engine, transport and load generation.”

**1:30–2:25 — Show how I measured it.**\
“I rehearsed on mocks, verified a real handoff, then swept long prompts, long
generations and mixed chat on two RTX 4090s. I measured both client latency and
server queues, KV and transfer metrics. I re-scored requests for joint SLOs,
verified which UCX transport was actually chosen, and followed up with a four-GPU
comparison where all engines had equal KV-cache bytes.”

**2:25–3:25 — Give two numbers and explain them.**\
“A 4,096-token 8B prompt produces 512 MiB of KV. Even the fastest tested TCP pod
took 780 ms to transfer it versus about 400 ms to prefill it. On four GPUs, the
decode-heavy burst was 4.52 req/s for DP4 versus 3.03 for 1P3D. The dedicated prefill
GPU was lightly used; three decoders don't replace four. At the same 3.39 req/s
offered load, however, P/D cut p99 token gaps from 38.7 to 25.2 ms while raising
TTFT from 77 to 241 ms.”

**3:25–4:20 — Show how I handled surprises.**\
“An unrestricted UCX configuration still used TCP, and shared memory didn't start.
I also saw greedy outputs diverge. The same issue reproduced without transfer in
aggregated-only controls; batch-invariant kernels restored exact matches there.
Those controls changed what I could claim about both transport and correctness.”

**4:20–5:00 — Recommendation and limits.**\
“On these pods, use aggregation by default. Consider splitting if the product
specifically cares about the longest pause and can tolerate slower first tokens.
No split setup won on mean token-time SLOs. I didn't test RDMA or cross-host
serving. Next I'd repeat the SLO crossings at sustained loads, then try a faster
verified link with everything else fixed.”

**Role emphasis:** for **ML Inference**, linger on chunked prefill, cache sizing,
client-visible gaps and batch numerics. For **ML Infrastructure**, emphasize the
control/data path distinction, protocol validation, budgeted orchestration and
recovery. For **ML Systems**, derive the throughput bound, explain why the dominant
stage changes, and use the cache and batching controls to defend the causal claims.

## Quick pre-interview revision

| Remember | Say it accurately |
| --- | --- |
| **Objective** | Measure the price of decode isolation: KV handoff latency and dedicated GPU capacity vs smoother streaming. |
| **Flow** | Client → proxy → prefill → metadata to proxy → decoder; decoder pulls KV directly through NIXL/UCX and streams through the proxy. |
| **Sizing** | 8B **128 KiB/token**, 1B **32 KiB/token**, **64-token** blocks; 4,096 8B tokens = **512 MiB**. Phase 6 fixed **27,136 tokens per engine**. |
| **Link** | 8B UCX TCP fit **396 → 689 → 335 MB/s** across pods. Best long-prompt example: **780 ms transfer vs ~400 ms prefill**. CPU causality unproven. |
| **Four-GPU result** | DP4 vs 1P3D: **4.52 vs 3.03 req/s** decode-heavy, **15.83 vs 6.30** ShareGPT (**burst**). At **3.39 offered req/s** decode-heavy: **77 vs 241 ms TTFT**, **38.7 vs 25.2 ms p99 ITL**. |
| **Goodput** | First token **and** token timing; **90% attainment** threshold. **77 DP4 wins / 5 split wins / 58 undetermined / 40 neither**. P/D wins were on worst gap only. |
| **What failed** | All transports allowed still yielded TCP; configured shared memory didn't start; host staging made the wire faster but produced long stalls. |
| **Correctness** | Greedy mismatches also reproduced without transfer; **32/32** in batch-invariant aggregated controls. Not a proof of universal P/D equivalence. |
| **Boundaries** | No cross-host/RDMA experiment. Bursts aren't steady-state capacity. The 75% decode allocation ratio and Phase 6 ShareGPT link mechanism are inferences. |

If you forget a number, state the mechanism and the comparison conditions before
guessing. In particular, keep the **burst**, the **matched offered-load sweep**, and
the **one-request transfer probe** separate. They answer different questions.

Optional evidence for verification: [final report](report.md) ·
[benchmark harness](benchmarking.md) ·
[raw transfer summaries](../results/phase5/kv_model.txt) ·
[four-GPU measurements](../results/phase6/Llama-3.1-8B-Instruct/points.csv) ·
[goodput data](../results/phase6/goodput/max_rate.csv).
