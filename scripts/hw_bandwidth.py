#!/usr/bin/env python3
"""Copy-bandwidth ceilings on a 2-GPU host: what any KV transport between the GPUs can reach.

Runs inside the pinned vLLM image (needs torch with CUDA). For a buffer of --mib MiB, times
each copy --repeats times after one warm-up and reports the median in GB/s (1e9 bytes/s):
  - GPU0 -> GPU1 and GPU1 -> GPU0 (peer-to-peer if CUDA allows it, otherwise staged by the
    driver through host memory),
  - host -> GPU and GPU -> host for each GPU, from pinned and from pageable host memory
    (vLLM's host KV buffer path copies between host and GPU inside engine steps; Phase 3
    measured about 2.7 GB/s there).
Also records torch.cuda.can_device_access_peer for both directions.

    python3 scripts/hw_bandwidth.py --out runs/S/hw
Exit code 3 if fewer than two CUDA devices are visible.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def timed_copy(torch, dst, src, devices: list[int], repeats: int) -> list[float]:
    def sync() -> None:
        for d in devices:
            torch.cuda.synchronize(d)

    times = []
    for i in range(repeats + 1):
        sync()
        start = time.perf_counter()
        dst.copy_(src)
        sync()
        if i:  # the first copy is a warm-up
            times.append(time.perf_counter() - start)
    return times


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mib", type=int, default=512)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", help="directory for hw_bandwidth.json and hw_bandwidth.txt")
    args = parser.parse_args(argv)

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() < 2:
        print(f"need 2 CUDA devices, found {torch.cuda.device_count()}", file=sys.stderr)
        return 3
    nbytes = args.mib * 2**20
    result: dict = {
        "bytes": nbytes, "repeats": args.repeats, "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "devices": [torch.cuda.get_device_name(i) for i in range(2)],
        "peer_access": {"0->1": torch.cuda.can_device_access_peer(0, 1),
                        "1->0": torch.cuda.can_device_access_peer(1, 0)},
        "copies": {},
    }

    def record(name: str, dst, src, devices: list[int]) -> None:
        times = timed_copy(torch, dst, src, devices, args.repeats)
        med = statistics.median(times)
        result["copies"][name] = {"median_gb_per_s": nbytes / med / 1e9,
                                  "times_s": [round(t, 6) for t in times]}

    gpu = [torch.empty(nbytes, dtype=torch.uint8, device=f"cuda:{i}") for i in range(2)]
    record("gpu0->gpu1", gpu[1], gpu[0], [0, 1])
    record("gpu1->gpu0", gpu[0], gpu[1], [0, 1])
    for memory in ("pinned", "pageable"):
        host = torch.empty(nbytes, dtype=torch.uint8, pin_memory=memory == "pinned")
        host.fill_(1)  # touch every page before timing
        for i in range(2):
            record(f"host->gpu{i} ({memory})", gpu[i], host, [i])
            record(f"gpu{i}->host ({memory})", host, gpu[i], [i])
        del host

    lines = [f"devices: {', '.join(result['devices'])}; torch {result['torch']}, "
             f"CUDA {result['cuda']}",
             f"peer access: 0->1 {result['peer_access']['0->1']}, "
             f"1->0 {result['peer_access']['1->0']}",
             f"copy bandwidth, {args.mib} MiB, median of {args.repeats}:"]
    lines += [f"  {name:24} {c['median_gb_per_s']:7.2f} GB/s"
              for name, c in result["copies"].items()]
    text = "\n".join(lines) + "\n"
    print(text, end="")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "hw_bandwidth.json").write_text(json.dumps(result, indent=2))
        (out / "hw_bandwidth.txt").write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
