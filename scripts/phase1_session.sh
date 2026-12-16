#!/usr/bin/env bash
# Phase 1 paid session on one 2-GPU pod, run inside the pinned vLLM image. Target: < 45 min.
#   preflight -> NIXL TCP check (cpu, cuda) -> model download -> 1P1D smoke with GPU and CPU
#   KV buffers -> metrics + logs -> runs/<session>.tar.gz
# Every step is recorded; a failing step does not abort later ones, so one session yields
# the maximum diagnostic evidence.
#   scripts/phase1_session.sh [SESSION_NAME]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../configs/versions.env
source configs/versions.env
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

SESSION="${1:-phase1-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN="$ROOT/runs/$SESSION"
TOPO=configs/topologies/a5000_1p1d.yaml
mkdir -p "$RUN"
exec > >(tee -a "$RUN/session.log") 2>&1

declare -A RESULT
step() { echo; echo "=== [$(date -u +%T)] $1"; }
record() { RESULT["$1"]=$2; echo "--- $1: $2"; }

step "preflight"
if scripts/preflight.sh "$RUN/preflight.txt"; then record preflight PASS; else record preflight FAIL; fi

for mem in cpu cuda; do
    step "NIXL TCP check ($mem memory)"
    if OUT_DIR="$RUN/nixl_check" scripts/nixl_tcp_check.sh local "$mem"; then
        record "nixl_$mem" PASS
    else
        record "nixl_$mem" FAIL
    fi
done

step "download $SMOKE_MODEL"
if python3 - "$SMOKE_MODEL" <<'EOF'
import sys

from huggingface_hub import snapshot_download

print(snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "tokenizer*"]))
EOF
then record download PASS; else record download FAIL; fi

# vLLM inherits this; UCX then logs which protocol/transport carried each KV transfer.
export UCX_PROTO_INFO=y

for buf in cuda cpu; do
    dir="$RUN/smoke_$buf"
    step "1P1D smoke, kv_buffer_device=$buf"
    python3 -m pdcluster.launcher render "$TOPO" --kv-buffer-device "$buf"
    python3 -m pdcluster.launcher up "$TOPO" --kv-buffer-device "$buf" --run-dir "$dir"
    trap 'python3 -m pdcluster.launcher down --run-dir "$dir"' EXIT
    if python3 -m pdcluster.launcher wait "$TOPO" --timeout 600; then
        python3 -m pdcluster.pd_smoke --prefill http://127.0.0.1:8100 \
            --decode http://127.0.0.1:8200 --model "$SMOKE_MODEL" --require-match \
            --out "$dir/smoke.json"
        case $? in
            0) record "smoke_$buf" PASS ;;
            2) record "smoke_$buf" "PASS (P/D output differs from reference; inspect smoke.json)" ;;
            *) record "smoke_$buf" FAIL ;;
        esac
        curl -s http://127.0.0.1:8100/metrics >"$dir/prefill_metrics.txt"
        curl -s http://127.0.0.1:8200/metrics >"$dir/decode_metrics.txt"
        grep -h "^vllm:nixl_" "$dir/decode_metrics.txt" | grep -v "_bucket" || true
        grep -h "KV Transfer metrics" "$dir"/*.log | tail -3 || true
    else
        record "smoke_$buf" "FAIL (engines not healthy)"
        tail -40 "$dir"/*.log
    fi
    python3 -m pdcluster.launcher down --run-dir "$dir"
    trap - EXIT
done

step "summary"
for k in preflight nixl_cpu nixl_cuda download smoke_cuda smoke_cpu; do
    printf '%-12s %s\n' "$k" "${RESULT[$k]:-not run}"
done | tee "$RUN/summary.txt"
tar czf "$RUN.tar.gz" -C "$ROOT/runs" "$SESSION"
echo "artifacts: $RUN.tar.gz"
