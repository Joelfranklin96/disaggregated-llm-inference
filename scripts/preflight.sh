#!/usr/bin/env bash
# Verify a GPU host matches configs/versions.env before any experiment time is spent.
# Runs inside the pinned vLLM image. Exit 1 if a hard requirement fails.
#   scripts/preflight.sh [OUTPUT_FILE]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../configs/versions.env
source "$ROOT/configs/versions.env"
OUT="${1:-$ROOT/runs/preflight.txt}"
mkdir -p "$(dirname "$OUT")"
exec > >(tee "$OUT") 2>&1

fail=0
bad() { echo "FAIL: $*"; fail=1; }

echo "== host"
hostname; date -u +%FT%TZ; nproc; free -g | head -2
echo "addresses: $(hostname -I 2>/dev/null || echo unknown)"
# UCX emulates the KV reads over TCP on the CPU, so KV bandwidth may depend on the CPU model
lscpu 2>/dev/null | grep -E "^(Model name|Socket|Core|Thread|CPU max MHz|NUMA node\(s\))" || true

echo "== gpus"
if ! nvidia-smi --query-gpu=index,name,memory.total,driver_version,pci.bus_id --format=csv; then
    bad "nvidia-smi unavailable"
fi
driver_major=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null \
    | head -1 | cut -d. -f1)
if [[ -z "$driver_major" || "$driver_major" -lt "$MIN_DRIVER_MAJOR" ]]; then
    bad "driver ${driver_major:-?} < required $MIN_DRIVER_MAJOR"
fi
echo "-- interconnect (PIX/PXB/PHB/SYS = PCIe path, NV# = NVLink)"
nvidia-smi topo -m || true

echo "== python stack"
python3 - "$VLLM_VERSION" "$NIXL_VERSION" <<'EOF' || fail=1
import importlib.metadata as md
import sys

import torch

want = {"vllm": sys.argv[1], "nixl": sys.argv[2]}
ok = True
for pkg in ("vllm", "nixl", "nixl-cu13", "torch", "flashinfer-python"):
    try:
        ver = md.version(pkg)
    except md.PackageNotFoundError:
        ver = None
    flag = ""
    if pkg in want and ver != want[pkg]:
        flag, ok = f"  <-- expected {want[pkg]}", False
    print(f"{pkg:18} {ver}{flag}")
print(f"torch cuda runtime {torch.version.cuda}, cuda available: {torch.cuda.is_available()}")
for i in range(torch.cuda.device_count()):
    print(f"  cuda:{i} {torch.cuda.get_device_name(i)} sm_{''.join(map(str, torch.cuda.get_device_capability(i)))}")
if not torch.cuda.is_available():
    ok = False
sys.exit(0 if ok else 1)
EOF

echo "== hugging face"
if [[ -n "${HF_TOKEN:-}" ]]; then echo "HF_TOKEN set"; else bad "HF_TOKEN not set (gated Llama models)"; fi

echo "== result"
if (( fail )); then echo "PREFLIGHT FAILED"; else echo "PREFLIGHT OK"; fi
exit "$fail"
