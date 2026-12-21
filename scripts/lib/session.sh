#!/usr/bin/env bash
# Shared helpers for the paid-session scripts (scripts/phase*_session.sh); sourced, not run.
# The caller sets RUN (session directory) and BUDGET_S (time budget, seconds); measure() also
# reads PROBE_PROMPTS and POINT_SECONDS. Every step is recorded in RESULT/ORDER; a failing step
# does not abort later ones, and once the budget is used up remaining steps are skipped.

declare -A RESULT
ORDER=()
ACTIVE=""      # engines dir of the running topology, stopped by stop_engines / on exit
BACKGROUND=""  # process group of a background load generator, stopped on exit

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
stop_background() {
    [[ -n $BACKGROUND ]] && kill -TERM -- "-$BACKGROUND" 2>/dev/null
    BACKGROUND=""
}
cleanup() {
    stop_background
    stop_engines
    [[ -n ${GPU_MON:-} ]] && kill "$GPU_MON" 2>/dev/null
}
trap cleanup EXIT

start_gpu_monitor() {  # GPU utilisation, memory and power every 5 s into $RUN/gpu.csv
    command -v nvidia-smi >/dev/null || return 0
    nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,power.draw \
        --format=csv -l 5 >"$RUN/gpu.csv" &
    GPU_MON=$!
}

start_engines() {  # start_engines DIR TOPOLOGY MODEL [launcher args]
    local dir=$1 topo=$2 model=$3
    shift 3
    mkdir -p "$dir"
    python3 -m pdcluster.launcher render "$topo" --model "$model" "$@" | tee "$dir/commands.txt"
    python3 -m pdcluster.launcher up "$topo" --model "$model" "$@" --run-dir "$dir/engines" \
        || return 1
    ACTIVE="$dir/engines"
    if ! python3 -m pdcluster.launcher wait "$topo" --model "$model" "$@" --timeout 1200 \
            --run-dir "$dir/engines"; then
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
            -e "specified by kv_cache_memory_bytes" -e "Extensible KV cache" \
            -e "Extended KV cache to" \
            -e "NIXL compatibility" -e "Model loading took" -e "torch.compile" \
            -e "Graph capturing" -e "init engine" "$f" \
            | sed -E 's/^.*\[[a-z_]+\.py:[0-9]+\] //' | head -n 40
    done
}

bench() { python3 -m pdcluster.bench "$@"; }
workload_args() { local w; for w in "$@"; do printf -- '-w\n%s\n' "$w"; done; }

measure() {  # measure KEY DIR TOPOLOGY MODEL PLAN_ARGS... -- WORKLOADS... [-- launcher args]
    # capacity probe -> rate plan (PLAN_ARGS: a probe dir or plan.json, plus plan options;
    # if the first one does not exist, plan from this probe alone) -> sweep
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
    if [[ ${#plan_args[@]} -gt 0 && ! -e ${plan_args[0]} ]]; then
        plan_args=("$dir/probe")  # nothing to align with: plan from our own probe
    fi
    run_step "$key/plan" bench plan "${plan_args[@]}" --out "$dir/plan.json" \
        --seconds "$POINT_SECONDS" || return 1
    run_step "$key/sweep" bench run "$topo" --model "$model" "${launch[@]}" --out "$dir/sweep" \
        --plan "$dir/plan.json"
}

download_model() {  # weights, config and tokenizer into the Hugging Face cache
    python3 - "$1" <<'EOF'
import sys

from huggingface_hub import snapshot_download

print(snapshot_download(sys.argv[1], allow_patterns=["*.json", "*.safetensors", "tokenizer*"]))
EOF
}

finish_session() {  # SESSION: print the step table, archive runs/SESSION
    step "summary"
    local k
    for k in "${ORDER[@]}"; do
        printf '%-48s %s\n' "$k" "${RESULT[$k]}"
    done | tee "$RUN/summary.txt"
    echo "elapsed: $((SECONDS / 60)) min" | tee -a "$RUN/summary.txt"
    tar czf "$RUN.tar.gz" -C "$(dirname "$RUN")" "$1"
    echo "artifacts: $RUN.tar.gz"
}
