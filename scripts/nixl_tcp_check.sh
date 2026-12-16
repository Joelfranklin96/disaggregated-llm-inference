#!/usr/bin/env bash
# NIXL point-to-point READ over UCX/TCP using NIXL's upstream basic_two_peers.py, unmodified.
# Proves the transport path (agent metadata exchange + UCX TCP data transfer) before vLLM uses it.
# It moves a 640-byte tensor: a correctness check, not a bandwidth measurement.
#
#   scripts/nixl_tcp_check.sh local [cpu|cuda]          # same host: target on GPU0, initiator on GPU1
#   scripts/nixl_tcp_check.sh target IP [cpu|cuda]      # cross-host, on host A (IP = host A address)
#   scripts/nixl_tcp_check.sh initiator IP [cpu|cuda]   # cross-host, on host B (IP = host A address)
# Env: NIXL_CHECK_PORT (default 5555), UCX_TLS (default tcp,cuda_copy), OUT_DIR.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../configs/versions.env
source "$ROOT/configs/versions.env"

mode="${1:?usage: $0 local|target|initiator [IP] [cpu|cuda]}"
if [[ $mode == local ]]; then ip=127.0.0.1; mem="${2:-cpu}"; else ip="${2:?IP required}"; mem="${3:-cpu}"; fi
[[ $mem == cpu || $mem == cuda ]] || { echo "memory must be cpu or cuda" >&2; exit 2; }

port="${NIXL_CHECK_PORT:-5555}"
out="${OUT_DIR:-$ROOT/runs/nixl_check}"
mkdir -p "$out"
example="$out/basic_two_peers.py"
[[ -f $example ]] || curl -fsSL "$NIXL_EXAMPLE_URL" -o "$example"

# TCP only (no RDMA transports); cuda_copy lets UCX stage GPU buffers through host memory.
export UCX_TLS="${UCX_TLS:-tcp,cuda_copy}"
# Print the UCX protocol chosen for each transfer, as evidence of which transport carried the data.
export UCX_PROTO_INFO=y

args=(--ip "$ip" --port "$port")
[[ $mem == cuda ]] && args+=(--use_cuda True)   # upstream parses this flag with type=bool

run() {  # role gpu
    CUDA_VISIBLE_DEVICES="$2" timeout 120 python3 "$example" --mode "$1" "${args[@]}" \
        >"$out/${1}_${mem}.log" 2>&1
}

echo "NIXL ${NIXL_VERSION} check: mode=$mode mem=$mem peer=$ip:$port UCX_TLS=$UCX_TLS"
case $mode in
    local)
        run target 0 & target_pid=$!
        sleep 3
        rc=0; run initiator "${INITIATOR_GPU:-1}" || rc=$?
        wait "$target_pid" || rc=$?
        ;;
    target) rc=0; run target 0 || rc=$? ;;
    initiator) rc=0; run initiator 0 || rc=$? ;;
    *) echo "unknown mode $mode" >&2; exit 2 ;;
esac

log="$out/${mode/local/initiator}_${mem}.log"
echo "UCX protocol selected for the NIXL READ (size range | method | transport/device):"
grep -A6 "remote memory read" "$log" | grep -E '\| +[0-9]' \
    | sed -E 's/^\[[^]]*\] \[[^]]*\] *//' | sort -u || true
# Upstream exits 0 even on verification failure, so success is judged from the log line.
if [[ $mode == target ]]; then
    [[ $rc -eq 0 ]] && grep -q "Test Complete" "$log" && { echo "PASS (target side)"; exit 0; }
elif [[ $rc -eq 0 ]] && grep -q "initiator Data verification passed" "$log"; then
    echo "PASS: NIXL READ over UCX ($UCX_TLS), $mem memory"; exit 0
fi
echo "FAIL (rc=$rc); see $out/*_${mem}.log"; tail -20 "$log"; exit 1
