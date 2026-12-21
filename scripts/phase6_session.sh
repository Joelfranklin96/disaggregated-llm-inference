#!/usr/bin/env bash
# Phase 6 paid session on one 4x RTX 4090 pod, run inside the pinned vLLM image. Target: ~75 min.
#   preflight -> datasets -> PCIe topology (nvidia-smi topo) -> 8B download
#   agg_dp4  aggregated, 4 data-parallel engines; per workload (decode_heavy, then sharegpt):
#            256-request capacity probe -> rates at 25/50/75/100% of it -> sweep -> one repeat
#            of the midpoint (the 50% rate)
#   pd_1p3d  1 prefill + 3 decode, KV over TCP (Phase 5's T0): KV probe first (records this
#            pod's link), then per workload: probe -> agg_dp4's rates, capped at 1.25x its own
#            capacity -> sweep -> repeat of the midpoint; then the KV path from the UCX tables
#   -> KV cost model, sweep tables, goodput, per-engine balance, repeats, archive
# Both topologies give every engine the same KV cache size (configs/topologies/4gpu_*.yaml).
# Every step is recorded; a failing step does not abort later ones. Once SESSION_BUDGET_MIN is
# used up, remaining steps are skipped so results can be pulled before the pod's stop deadline.
#   scripts/phase6_session.sh [SESSION_NAME]
# Knobs (environment): MODEL, WORKLOADS, POINT_SECONDS, PROBE_PROMPTS, KV_PROBE_ARGS,
# SESSION_BUDGET_MIN, AGG_TOPOLOGY, PD_TOPOLOGY, SKIP_DOWNLOAD, SKIP_PREFLIGHT, SKIP_HW.
# Local rehearsal against the mock engines: docs/phase6_runbook.md.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../configs/versions.env
source configs/versions.env
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

SESSION="${1:-phase6-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN="$ROOT/runs/$SESSION"
AGG="${AGG_TOPOLOGY:-configs/topologies/4gpu_agg_dp4.yaml}"
PD="${PD_TOPOLOGY:-configs/topologies/4gpu_1p3d.yaml}"
MODEL="${MODEL:-$MAIN_MODEL}"
M="${MODEL##*/}"
read -r -a WORKLOAD_LIST <<<"${WORKLOADS:-decode_heavy sharegpt}"
read -r -a KV_PROBE_EXTRA <<<"${KV_PROBE_ARGS:-}"
POINT_SECONDS="${POINT_SECONDS:-60}"
PROBE_PROMPTS="${PROBE_PROMPTS:-256}"
# Checked when a step starts, so the last step can overrun it (a sharegpt sweep, about 6 min):
# 10 min bring-up + 100 + 6 + 5 to pull stays inside the pod's 2.5 h stop.
BUDGET_S=$(( ${SESSION_BUDGET_MIN:-100} * 60 ))
declare -A KV_BYTES_PER_TOKEN=(
    [Llama-3.1-8B-Instruct]=131072 [Llama-3.2-1B-Instruct]=32768 [mock-llama]=131072)
mkdir -p "$RUN"
exec > >(tee -a "$RUN/session.log") 2>&1
# shellcheck source=lib/session.sh
source scripts/lib/session.sh
start_gpu_monitor

probe_saturated() {  # probe_saturated KEY PROBE_DIR WORKLOAD: did requests queue at rate=inf?
    local verdict
    verdict=$(python3 - "$2/$3/rate=inf/summary.json" <<'EOF'
import json
import sys

r = json.load(open(sys.argv[1]))[0]
waiting = {k: v for k, v in r.items() if k.endswith("_max_waiting")}
print(("SATURATED" if any(v > 0 for v in waiting.values()) else "NOT SATURATED")
      + f" (peak waiting {waiting or 'not recorded'})")
EOF
    ) || verdict="UNKNOWN (no probe summary)"
    record "$1" "$verdict"
}

midpoint() {  # midpoint PLAN WORKLOAD: "rate prompts" of the plan's middle point
    python3 - "$1" "$2" <<'EOF'
import json
import sys

points = json.load(open(sys.argv[1]))["workloads"][sys.argv[2]]
p = points[(len(points) - 1) // 2]
print(p["rate"], p["num_prompts"])
EOF
}

measure_workload() {  # KEY DIR TOPOLOGY WORKLOAD PLAN_SOURCE [plan args]
    # probe -> plan (from PLAN_SOURCE, a probe dir) -> sweep -> one repeat of the midpoint
    local key=$1 dir=$2 topo=$3 w=$4 src=$5 rate n
    shift 5
    in_budget "$key" || return 1
    run_step "$key/probe" bench run "$topo" --model "$MODEL" --out "$dir/probe" --rates inf \
        --num-prompts "$PROBE_PROMPTS" -w "$w"
    probe_saturated "$key/probe_saturated" "$dir/probe" "$w"
    [[ -e $src ]] || src="$dir/probe"  # no capacity to align with: plan from this probe alone
    run_step "$key/plan" bench plan "$src" "$@" --out "$dir/plan_$w.json" \
        --seconds "$POINT_SECONDS" || return 1
    run_step "$key/sweep" bench run "$topo" --model "$MODEL" --out "$dir/sweep" \
        --plan "$dir/plan_$w.json" -w "$w"
    read -r rate n < <(midpoint "$dir/plan_$w.json" "$w") || return 1
    run_step "$key/repeat" bench run "$topo" --model "$MODEL" --out "$dir/repeat_1" -w "$w" \
        --rates "$rate" --num-prompts "$n"
}

run_agg() {
    local dir="$RUN/$M/agg_dp4" key="$M/agg_dp4" w
    step "$key: aggregated, 4 data-parallel engines ($AGG)"
    in_budget "$key" || return
    if ! start_engines "$dir" "$AGG" "$MODEL"; then
        record "$key/up" FAIL; stop_engines; return
    fi
    record "$key/up" PASS
    for w in "${WORKLOAD_LIST[@]}"; do
        measure_workload "$key/$w" "$dir" "$AGG" "$w" "$dir/probe"
    done
    stop_engines
}

run_pd() {
    local dir="$RUN/$M/pd_1p3d" key="$M/pd_1p3d" w probe=()
    step "$key: 1 prefill + 3 decode, KV over TCP ($PD)"
    in_budget "$key" || return
    if ! start_engines "$dir" "$PD" "$MODEL"; then
        record "$key/up" FAIL; stop_engines; return
    fi
    record "$key/up" PASS
    run_step "$key/kv_probe" python3 -m pdcluster.kv_probe run "$PD" --model "$MODEL" \
        --out "$dir/kv_probe.json" "${KV_PROBE_EXTRA[@]}"
    for w in "${WORKLOAD_LIST[@]}"; do
        # agg_dp4's capacities, limited by this topology's own: the same offered loads
        measure_workload "$key/$w" "$dir" "$PD" "$w" "$RUN/$M/agg_dp4/probe" --limit "$dir/probe"
    done
    stop_engines
    [[ -f $dir/kv_probe.json ]] && probe=(--kv-probe "$dir/kv_probe.json")
    if python3 -m pdcluster.transport verify "$dir/engines" --expect '^tcp/(?!lo$)' \
        "${probe[@]}" --bytes-per-token "${KV_BYTES_PER_TOKEN[$M]:-0}" --name T0 --out "$dir"
    then record "$key/path" VERIFIED
    else record "$key/path" "NOT VERIFIED (see transport.txt)"; fi
}

if [[ -z ${SKIP_PREFLIGHT:-} ]]; then
    step "preflight"
    run_step preflight scripts/preflight.sh "$RUN/preflight.txt"
fi
step "datasets"
run_step datasets bench fetch

if [[ -z ${SKIP_HW:-} ]]; then
    step "PCIe topology"
    mkdir -p "$RUN/hw"
    { nvidia-smi topo -m; echo; nvidia-smi topo -p2p r; } >"$RUN/hw/topology.txt" 2>&1
    cat "$RUN/hw/topology.txt"
fi

if [[ -z ${SKIP_DOWNLOAD:-} ]]; then
    step "$M: download"
    run_step "$M/download" download_model "$MODEL"
fi

# vLLM inherits this; UCX then logs which protocol/transport carried each KV transfer.
export UCX_PROTO_INFO=y

run_agg
run_pd

step "analysis"
python3 -m pdcluster.kv_probe analyze "$RUN" --out "$RUN" | tee "$RUN/kv_model.txt"
cat "$RUN"/*/pd_*/transport.txt >"$RUN/transport.txt" 2>/dev/null
cat "$RUN/transport.txt"
for sweep in "$RUN"/*/agg_dp4/sweep "$RUN"/*/pd_1p3d/sweep; do
    [[ -d $sweep ]] || continue
    echo "## ${sweep#"$RUN"/}"
    bench summarize "$sweep"
done | tee "$RUN/sweeps.txt"
existing=()
for sweep in "$RUN"/*/agg_dp4/sweep "$RUN"/*/pd_1p3d/sweep; do
    [[ -d $sweep ]] && existing+=("$sweep")
done
if (( ${#existing[@]} )); then
    bench goodput "${existing[@]}" --out "$RUN/goodput" >"$RUN/goodput.log"
    bench balance "$RUN/$M" --out "$RUN/balance.csv" | tee "$RUN/balance.txt"
fi
for dir in "$RUN/$M/agg_dp4" "$RUN/$M/pd_1p3d"; do
    [[ -d $dir/sweep && -d $dir/repeat_1 ]] || continue
    bench repeats "$dir/sweep" "$dir/repeat_1" --out "$dir/repeats.csv"
done | tee "$RUN/repeats.txt"

finish_session "$SESSION"
