# Phase 1 results: first hardware validation

**Session:** 2026-12-16, RunPod Secure Cloud, pod with 2x NVIDIA GeForce RTX 4090 (24 GB each).
**Outcome:** every check passed. vLLM prefill/decode disaggregation with KV-cache transfer over
NIXL/UCX TCP works end to end with the pinned stack, and decode output from transferred KV is
identical to non-disaggregated output.

**Cost:** $0.99 (0.56 h at $1.78/hr), recorded in `costs/ledger.csv`.

Evidence is in [`results/phase1/`](../results/phase1/) (artifact index at the end).

## Hardware substitution

The plan specified 2x RTX A5000. Secure Cloud had no 2-GPU capacity for A5000, A4500, A6000 or
L40S at the time (each create request was refused with "no instances available"; refused
requests cost nothing). 2x RTX 4090 was available. Phase 1 validates software, transport and
protocol, not GPU-specific performance, so the substitution does not affect its conclusions.

## Stack as observed on the host

| Component | Expected (`configs/versions.env`) | Observed |
| --- | --- | --- |
| Image | `vllm/vllm-openai@sha256:2bc6605f...` | same (pulled by digest) |
| Host driver | >= 580 | 595.112.13 |
| vLLM | 0.35.0 | 0.35.0 |
| NIXL | 1.5.2 | 1.5.2 (`nixl-cu13`) |
| CUDA runtime | 13.2 | 13.2 (torch 2.14.0+cu132) |
| FlashInfer | - | 0.7.6.post1 |
| GPUs | - | 2x RTX 4090 (sm_89), PCIe, no NVLink (`nvidia-smi topo`: `NODE`) |

## Checks

| Step | Result | What it shows |
| --- | --- | --- |
| Preflight | PASS | Driver, GPUs and in-image versions match the pinned manifest; `HF_TOKEN` delivered via RunPod secret. |
| NIXL check, CPU memory | PASS | NIXL's upstream `basic_two_peers.py` READ over UCX, carried by `tcp/eth0`. |
| NIXL check, GPU memory | PASS | Same with GPU tensors on both sides (GPU0 -> GPU1), staged via `cuda_copy`. |
| Model download | PASS | Gated `meta-llama/Llama-3.2-1B-Instruct` fetched with the token. |
| 1P1D smoke, KV buffer on GPU | PASS | 4/4 requests completed, **4/4 greedy outputs identical** to the reference, 0 failed transfers, 0 expired KV leases. |
| 1P1D smoke, KV buffer on CPU | PASS | Same: 4/4 completed, 4/4 identical, 0 failures. |

The smoke prompts were 6, 15, 10 and 1,448 tokens long, 32 output tokens each. The reference
is the prefill instance serving the same request normally; a `kv_producer` instance still
accepts ordinary requests.

UCX reports the NIXL READ as `software emulation | tcp/eth0`: TCP has no native one-sided
read, so UCX implements it with messages. This is the transport path every Phase 3 transfer
measurement will reflect.

## KV transfer observations

These are four transfers per variant, the first of which includes connection setup. They
validate the accounting; they are not benchmarks (that is Phase 3).

**Bytes match the model exactly, with 64-token blocks.** Llama-3.2-1B stores
16 layers x 8 KV heads x 64 dims x 2 (K and V) x 2 bytes = 32 KiB per token. The
`vllm:nixl_bytes_transferred` histogram puts each short prompt's transfer in the
(512 KiB, 2 MiB] bucket, i.e. one 64-token block of 2 MiB. Total transferred:
54,525,952 bytes = 26 blocks x 2 MiB = 3 short prompts (1 block each) + 23 blocks for the
1,448-token prompt. With 16-token blocks the short prompts would have been 512 KiB each, so the
block size in this configuration is 64 tokens.

**Transfer time distribution** (`vllm:nixl_xfer_time_seconds`, decode side):

| KV buffer | <= 5 ms | 5-10 ms | 10-25 ms | 75-100 ms | 100-200 ms | Sum |
| --- | --- | --- | --- | --- | --- | --- |
| GPU (`cuda`) | 0 | 2 | 1 | 0 | 1 | 157 ms |
| CPU (`cpu`) | 2 | 0 | 1 | 1 | 0 | 106 ms |

Aggregate effective rate: about 350 MB/s with GPU buffers and about 510 MB/s with CPU buffers
(same 54.5 MB). The CPU-buffer path being faster over TCP is plausible: with GPU buffers, UCX
TCP has to stage every block through host memory via `cuda_copy`, which the CPU-buffer variant
avoids at transfer time. Four samples cannot establish this; Phase 3 measures it properly
across prompt lengths.

## Engine observations

From the vLLM logs (kept locally, not committed):

- vLLM 0.35.0 loads Llama-3.2-1B through its **Transformers modeling backend**
  (`TransformersForCausalLM`, with fused QKV and gate/up projections and vLLM attention), with
  FlashAttention 2 for all 16 attention layers. Worth confirming for Llama-3.1-8B in Phase 3,
  since it affects performance comparisons.
- `NixlConnector` resolves to `NixlPullConnector` and switches the KV cache to the
  `LBHNC` layout "for better xfer performance".
- The **NIXL compatibility check passed** between prefill and decode (matching hash). This is
  the check that will matter for H100 -> L40S in Phase 5.
- KV cache capacity at `--gpu-memory-utilization=0.85` on a 24 GB GPU: 17.09 GiB,
  560,064 tokens.
- Engine startup with `--enforce-eager`: 42-44 s per instance (both start in parallel).

## Issue found and fixed

`pd_smoke` reported `num_kv_blocks: 1` for every prompt, including the 1,448-token one. vLLM
returns `remote_block_ids` nested per KV cache group (`[[...]]`), and the client counted only
the outer list. Fixed by counting leaf ids (`count_block_ids` in `src/pdcluster/pd_smoke.py`).
The mock engine now returns the same nested shape and uses 64-token blocks, so the local tests
exercise the real format. The committed `smoke.json` files predate the fix and still show
`num_kv_blocks: 1`; the block counts above come from the NIXL metrics instead.

## Operational lessons

- **Bring-up dominates short sessions.** About 20-25 minutes passed between pod creation and
  SSH being ready, mostly the vLLM image pull; the session itself took 2 minutes. Later
  sessions should batch as much work per pod as possible.
- **Capacity, not price, is the main constraint.** Four GPU types were unavailable as 2-GPU
  Secure Cloud pods. Paid phases need an ordered fallback list of GPU types.
- **Community Cloud pods are not guaranteed a public IP**, which our SSH-based file transfer
  needs; Secure Cloud always has one.
- The pod's own address was a private container IP (`172.19.0.2`), confirming that cross-host
  NIXL over TCP needs hosts on a shared private network (the AWS single-subnet plan for
  Phase 5), not port-mapped container hosts.

## Artifact index (`results/phase1/`)

| File | Content |
| --- | --- |
| `summary.txt` | Pass/fail per step |
| `session.log` | Full console output of `scripts/phase1_session.sh` |
| `preflight.txt` | Host, GPU, driver, topology and package versions |
| `smoke_cuda/`, `smoke_cpu/` | Per variant: `smoke.json` (per-prompt outputs, timings, match), `prefill-0.cmd` / `decode-0.cmd` (exact `vllm serve` commands), `decode_nixl_metrics.txt` (all `vllm:nixl_*` metrics from the decode instance) |

Engine logs, full Prometheus dumps and UCX protocol tables stay in `runs/` (git-ignored).
