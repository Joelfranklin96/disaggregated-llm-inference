#!/usr/bin/env bash
# Phase 3 paid session on one 2-GPU pod, run inside the pinned vLLM image. Target: ~2 h.
#   preflight -> datasets, then for each model (1B, then 8B):
#     agg     aggregated baseline (2 data-parallel engines): capacity probe -> rate plan -> sweep
#     pd_cuda 1P1D, KV staged in GPU memory: output equivalence -> KV probe -> probe -> sweep
#     pd_cpu  1P1D, KV staged in host memory: equivalence -> KV probe -> probe -> sweep
#   -> KV cost model -> runs/<session>.tar.gz
# The P/D sweeps reuse the aggregated rates (capped near their own capacity), so both
# modes are compared at the same offered load. Every step is recorded; a failing step does
# not abort later ones. Once SESSION_BUDGET_MIN is used up, remaining steps are skipped so
# results can be pulled before the pod's stop deadline.
#   scripts/phase3_session.sh [SESSION_NAME]
# Knobs (environment): MODELS, WORKLOADS, CPU_WORKLOADS, POINT_SECONDS, PROBE_PROMPTS,
# EQUIV_PROMPTS, SHAREGPT, SESSION_BUDGET_MIN, PD_TOPOLOGY, AGG_TOPOLOGY, SKIP_DOWNLOAD,
# SKIP_PREFLIGHT. Local rehearsal against the mock engines: see docs/phase3_runbook.md.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../configs/versions.env
source configs/versions.env
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

SESSION="${1:-phase3-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN="$ROOT/runs/$SESSION"
PD="${PD_TOPOLOGY:-configs/topologies/2gpu_1p1d.yaml}"
AGG="${AGG_TOPOLOGY:-configs/topologies/2gpu_agg_dp2.yaml}"
read -r -a MODEL_LIST <<<"${MODELS:-$SMOKE_MODEL $MAIN_MODEL}"
read -r -a WORKLOAD_LIST <<<"${WORKLOADS:-sharegpt prefill_heavy decode_heavy}"
read -r -a CPU_WORKLOAD_LIST <<<"${CPU_WORKLOADS:-prefill_heavy}"
POINT_SECONDS="${POINT_SECONDS:-60}"
PROBE_PROMPTS="${PROBE_PROMPTS:-64}"
EQUIV_PROMPTS="${EQUIV_PROMPTS:-32}"
BUDGET_S=$(( ${SESSION_BUDGET_MIN:-150} * 60 ))
SHAREGPT="${SHAREGPT:-data/ShareGPT_V3_unfiltered_cleaned_split.json}"
mkdir -p "$RUN"
exec > >(tee -a "$RUN/session.log") 2>&1

declare -A RESULT
ORDER=()
ACTIVE=""
step() { echo; echo "=== [$(date -u +%T) +$((SECONDS / 60))m] $1"; }
record() { RESULT["$1"]=$2; ORDER+=("$1"); echo "--- $1: $2"; }
in_budget() {  # in_budget KEY: false (and recorded) once the session's time budget is spent
    (( SECONDS < BUDGET_S )) && return 0
    record "$1" "SKIPPED (time budget of $((BUDGET_S / 60)) min used)"
    return 1
}
run_step() {  # run_step KEY CMD...: record PASS/FAIL with the step's duration
    local key=$1 t0=$SECONDS rc
    shift
    in_budget "$key" || return 1
    "$@"
    rc=$?
    if (( rc == 0 )); then record "$key" "PASS ($((SECONDS - t0))s)"
    else record "$key" "FAIL (exit $rc, $((SECONDS - t0))s)"; fi
    return "$rc"
}

stop_engines() {
    [[ -n $ACTIVE ]] && python3 -m pdcluster.launcher down --run-dir "$ACTIVE"
    ACTIVE=""
}
cleanup() {
    stop_engines
    [[ -n ${GPU_MON:-} ]] && kill "$GPU_MON" 2>/dev/null
}
trap cleanup EXIT

start_engines() {  # start_engines DIR TOPOLOGY MODEL [launcher args]
    local dir=$1 topo=$2 model=$3
    shift 3
    mkdir -p "$dir"
    python3 -m pdcluster.launcher render "$topo" --model "$model" "$@" | tee "$dir/commands.txt"
    python3 -m pdcluster.launcher up "$topo" --model "$model" "$@" --run-dir "$dir/engines" \
        || return 1
    ACTIVE="$dir/engines"
    if ! python3 -m pdcluster.launcher wait "$topo" --model "$model" "$@" --timeout 1200; then
        tail -n 40 "$dir"/engines/*.log
        return 1
    fi
    engine_info "$dir/engines" >"$dir/engine_info.txt"
    cat "$dir/engine_info.txt"
}

engine_info() {  # what vLLM chose at startup: modeling/attention backend, KV cache, compile
    local f
    for f in "$1"/*.log; do
        echo "## $(basename "$f")"
        grep -F -e "Resolved architecture" -e "modeling backend" -e "Backends selected" \
            -e "  attention |" -e "  linear " -e "Detected attention backend" \
            -e "KV cache layout" -e "Available KV cache memory" -e "GPU KV cache size" \
            -e "NIXL compatibility" -e "Model loading took" -e "torch.compile" \
            -e "Graph capturing" -e "init engine" "$f" \
            | sed -E 's/^.*\[[a-z_]+\.py:[0-9]+\] //' | head -n 40
    done
}

bench() { python3 -m pdcluster.bench "$@"; }
workload_args() { local w; for w in "$@"; do printf -- '-w\n%s\n' "$w"; done; }

measure() {  # measure KEY DIR TOPOLOGY MODEL PLAN_ARGS... -- WORKLOADS... [-- launcher args]
    local key=$1 dir=$2 topo=$3 model=$4
    shift 4
    local plan_args=() wl=() launch=()
    while [[ $# -gt 0 && $1 != -- ]]; do plan_args+=("$1"); shift; done
    shift
    while [[ $# -gt 0 && $1 != -- ]]; do wl+=("$1"); shift; done
    [[ $# -gt 0 ]] && shift && launch=("$@")
    local -a w_args
    mapfile -t w_args < <(workload_args "${wl[@]}")
    run_step "$key/probe" bench run "$topo" --model "$model" "${launch[@]}" --out "$dir/probe" \
        --rates inf --num-prompts "$PROBE_PROMPTS" "${w_args[@]}"
    if [[ ${#plan_args[@]} -gt 0 && ! -d ${plan_args[0]} ]]; then
        plan_args=("$dir/probe")  # no aggregated probe to align with: plan from our own
    fi
    run_step "$key/plan" bench plan "${plan_args[@]}" --out "$dir/plan.json" \
        --seconds "$POINT_SECONDS" || return 1
    run_step "$key/sweep" bench run "$topo" --model "$model" "${launch[@]}" --out "$dir/sweep" \
        --plan "$dir/plan.json"
}

if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
        --format=csv -l 5 >"$RUN/gpu.csv" &
    GPU_MON=$!
fi

if [[ -z ${SKIP_PREFLIGHT:-} ]]; then
    step "preflight"
    run_step preflight scripts/preflight.sh "$RUN/preflight.txt"
fi
step "datasets"
run_step datasets bench fetch

# vLLM inherits this; UCX then logs which protocol/transport carried each KV transfer.
export UCX_PROTO_INFO=y

for model in "${MODEL_LIST[@]}"; do
    m="${model##*/}"
    base="$RUN/$m"
    if [[ -z ${SKIP_DOWNLOAD:-} ]]; then
        step "$m: download"
        run_step "$m/download" python3 - "$model" <<'EOF'
import sys

from huggingface_hub import snapshot_download

print(snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "tokenizer*"]))
EOF
    fi

    step "$m: aggregated baseline, 2 data-parallel engines"
    if in_budget "$m/agg"; then
        if start_engines "$base/agg" "$AGG" "$model"; then
            record "$m/agg/up" PASS
            measure "$m/agg" "$base/agg" "$AGG" "$model" "$base/agg/probe" -- \
                "${WORKLOAD_LIST[@]}"
        else
            record "$m/agg/up" FAIL
        fi
        stop_engines
    fi

    for buf in cuda cpu; do
        key="$m/pd_$buf"
        dir="$base/pd_$buf"
        step "$key: 1P1D, KV buffer in $buf memory"
        in_budget "$key" || continue
        if ! start_engines "$dir" "$PD" "$model" --kv-buffer-device "$buf"; then
            record "$key/up" FAIL
            stop_engines
            continue
        fi
        record "$key/up" PASS
        equiv=(--topology "$PD" --model "$model" --reset-cache --require-match
               --out "$dir/equivalence.json")
        if [[ $buf == cuda ]]; then
            equiv+=(--sharegpt "$SHAREGPT" --num-prompts "$EQUIV_PROMPTS" --max-tokens 128)
        fi
        if in_budget "$key/equivalence"; then
            python3 -m pdcluster.pd_smoke "${equiv[@]}"
            case $? in
                0) record "$key/equivalence" PASS ;;
                2) record "$key/equivalence" "MISMATCH (transfers ok; see equivalence.json)" ;;
                *) record "$key/equivalence" FAIL ;;
            esac
        fi
        run_step "$key/kv_probe" python3 -m pdcluster.kv_probe run "$PD" --model "$model" \
            --kv-buffer-device "$buf" --out "$dir/kv_probe.json"
        wl=("${WORKLOAD_LIST[@]}")
        [[ $buf == cpu ]] && wl=("${CPU_WORKLOAD_LIST[@]}")
        measure "$key" "$dir" "$PD" "$model" "$base/agg/probe" --limit "$dir/probe" -- \
            "${wl[@]}" -- --kv-buffer-device "$buf"
        stop_engines
    done
done

step "KV transfer cost model"
python3 -m pdcluster.kv_probe analyze "$RUN" --out "$RUN" | tee "$RUN/kv_model.txt"

step "sweeps"
for sweep in "$RUN"/*/*/sweep; do
    [[ -d $sweep ]] || continue
    echo "## ${sweep#"$RUN"/}"
    bench summarize "$sweep"
done | tee "$RUN/sweeps.txt"

step "summary"
for k in "${ORDER[@]}"; do
    printf '%-44s %s\n' "$k" "${RESULT[$k]}"
done | tee "$RUN/summary.txt"
echo "elapsed: $((SECONDS / 60)) min" | tee -a "$RUN/summary.txt"
tar czf "$RUN.tar.gz" -C "$ROOT/runs" "$SESSION"
echo "artifacts: $RUN.tar.gz"
