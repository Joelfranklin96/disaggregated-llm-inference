#!/usr/bin/env bash
# Phase 5 paid session on one 2x RTX 4090 pod, run inside the pinned vLLM image. Target: ~2.3 h.
#   preflight -> datasets
#   5a  hardware ceilings: nvidia-smi topology, peer access, copy bandwidth (hw_bandwidth.py)
#   5b  transport variants T0-T3 (+ optional T4 for the first model) for each model: engines ->
#       kv_probe -> transport verify (UCX path from the logs, bytes/token, bandwidth fit);
#       the fastest verified variant of the first model (8B) is used for every P/D sweep
#   5c  8B: aggregated DP2 sweep at the Phase 3 rates, 1P1D sweep on the selected transport
#       (Phase 3 rates, replanned if P/D capacity rises above the old cap)
#   5e  8B: repeats of the key points (sharegpt 2.21, prefill_heavy 0.796) for both modes
#   5d  equivalence controls, 8B then 1B: C0 compiled P/D vs reference (Phase 3 repeat), C3
#       eager P/D vs eager reference, C1 aggregated GPU0 vs GPU1, C2 GPU0 idle vs under load,
#       optional C5 = C1/C2 with VLLM_BATCH_INVARIANT=1; all with logprob margins (C4)
#   5c  1B sweeps last, so the time budget skips them first
#   -> KV cost model, transport table, sweep tables, goodput, equivalence table, archive
# Every step is recorded; a failing step does not abort later ones. Once SESSION_BUDGET_MIN is
# used up, remaining steps are skipped so results can be pulled before the pod's stop deadline.
#   scripts/phase5_session.sh [SESSION_NAME]
# Knobs (environment): MODELS, WORKLOADS, VARIANTS, OPTIONAL_VARIANTS, PLAN_DIR, REPEATS,
# REPEAT_POINTS, POINT_SECONDS, PROBE_PROMPTS, EQUIV_PROMPTS, EQUIV_TOKENS, SHAREGPT,
# KV_PROBE_ARGS, C2_WORKLOAD, C2_CONCURRENCY, C2_PROMPTS, C2_RAMP_S, SKIP_C5, SKIP_HW,
# SESSION_BUDGET_MIN, AGG_TOPOLOGY, X2_TOPOLOGY, X2_BI_TOPOLOGY, PD_TOPOLOGY_OVERRIDE,
# SKIP_DOWNLOAD, SKIP_PREFLIGHT. Local rehearsal against the mock engines: docs/phase5_runbook.md.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck source=../configs/versions.env
source configs/versions.env
export PYTHONPATH="$ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

SESSION="${1:-phase5-$(date -u +%Y%m%dT%H%M%SZ)}"
RUN="$ROOT/runs/$SESSION"
T=configs/topologies
AGG="${AGG_TOPOLOGY:-$T/2gpu_agg_dp2.yaml}"
X2="${X2_TOPOLOGY:-$T/2gpu_agg_x2.yaml}"
X2_BI="${X2_BI_TOPOLOGY:-$T/2gpu_agg_x2_batch_invariant.yaml}"
EAGER="$T/2gpu_1p1d_eager.yaml"
declare -A VARIANT_TOPO=(
    [T0]=$T/2gpu_1p1d.yaml [T1]=$T/2gpu_1p1d_t1_loopback.yaml [T2]=$T/2gpu_1p1d_t2_ucx_all.yaml
    [T3]=$T/2gpu_1p1d_t3_shm.yaml [T4]=$T/2gpu_1p1d_t4_threads8.yaml)
# Python regexes every UCX transport carrying the KV READ must match for the variant to pass.
declare -A VARIANT_EXPECT=(
    [T0]='^tcp/(?!lo$)' [T1]='^tcp/lo$' [T2]='^cuda_ipc/' [T3]='^(posix|sysv|cma|knem|xpmem)/'
    [T4]='^tcp/(?!lo$)')
if [[ -n ${PD_TOPOLOGY_OVERRIDE:-} ]]; then  # rehearsal: every P/D topology -> the mock
    for v in "${!VARIANT_TOPO[@]}"; do VARIANT_TOPO[$v]=$PD_TOPOLOGY_OVERRIDE; done
    EAGER=$PD_TOPOLOGY_OVERRIDE
fi
declare -A KV_BYTES_PER_TOKEN=(
    [Llama-3.1-8B-Instruct]=131072 [Llama-3.2-1B-Instruct]=32768 [mock-llama]=131072)

read -r -a MODEL_LIST <<<"${MODELS:-$MAIN_MODEL $SMOKE_MODEL}"
read -r -a WORKLOAD_LIST <<<"${WORKLOADS:-sharegpt prefill_heavy decode_heavy}"
read -r -a VARIANT_LIST <<<"${VARIANTS:-T0 T1 T2 T3}"
read -r -a OPTIONAL_LIST <<<"${OPTIONAL_VARIANTS-T4}"
read -r -a REPEAT_LIST <<<"${REPEAT_POINTS:-sharegpt:2.21:133 prefill_heavy:0.796:48}"
read -r -a KV_PROBE_EXTRA <<<"${KV_PROBE_ARGS:-}"
PLAN_DIR="${PLAN_DIR:-results/phase3}"
REPEATS="${REPEATS:-3}"
POINT_SECONDS="${POINT_SECONDS:-60}"
PROBE_PROMPTS="${PROBE_PROMPTS:-64}"
EQUIV_PROMPTS="${EQUIV_PROMPTS:-32}"
EQUIV_TOKENS="${EQUIV_TOKENS:-128}"
C2_WORKLOAD="${C2_WORKLOAD:-decode_heavy}"
C2_CONCURRENCY="${C2_CONCURRENCY:-16}"
C2_PROMPTS="${C2_PROMPTS:-2000}"
C2_RAMP_S="${C2_RAMP_S:-30}"
# Checked when a step starts, so the last step can overrun it (the longest, a 1B sweep, takes
# about 14 min): 25 min bring-up + 165 + 14 stays inside the pod's 3.5 h stop with time to pull.
BUDGET_S=$(( ${SESSION_BUDGET_MIN:-165} * 60 ))
SHAREGPT="${SHAREGPT:-data/ShareGPT_V3_unfiltered_cleaned_split.json}"
mkdir -p "$RUN"
exec > >(tee -a "$RUN/session.log") 2>&1
# shellcheck source=lib/session.sh
source scripts/lib/session.sh
start_gpu_monitor
FAST=T0

short() { echo "${1##*/}"; }
w_args() { mapfile -t "$1" < <(workload_args "${WORKLOAD_LIST[@]}"); }

transport_variant() {  # transport_variant MODEL VARIANT: engines -> kv_probe -> verify path
    local model=$1 v=$2 m dir key topo probe=()
    m=$(short "$model"); dir="$RUN/$m/transport/$v"; key="$m/transport/$v"
    topo=${VARIANT_TOPO[$v]}
    step "$key: $topo"
    in_budget "$key" || return
    if start_engines "$dir" "$topo" "$model"; then
        record "$key/up" PASS
        run_step "$key/kv_probe" python3 -m pdcluster.kv_probe run "$topo" --model "$model" \
            --out "$dir/kv_probe.json" "${KV_PROBE_EXTRA[@]}"
    else
        record "$key/up" FAIL
    fi
    stop_engines
    [[ -f $dir/kv_probe.json ]] && probe=(--kv-probe "$dir/kv_probe.json")
    if python3 -m pdcluster.transport verify "$dir/engines" --expect "${VARIANT_EXPECT[$v]}" \
        "${probe[@]}" --bytes-per-token "${KV_BYTES_PER_TOKEN[$m]:-0}" --name "$v" --out "$dir"
    then record "$key/path" VERIFIED
    else record "$key/path" "NOT VERIFIED (see transport.txt)"; fi
}

select_transport() {  # FAST := fastest verified variant of model $1, else T0 (Phase 3 path)
    local m best rc
    m=$(short "$1")
    best=$(python3 -m pdcluster.transport fastest "$RUN/$m"/transport/*/transport.json)
    rc=$?
    if (( rc == 0 )) && [[ -n ${VARIANT_TOPO[$best]:-} ]]; then
        FAST=$best
        record "transport/selected" "$FAST (fastest verified for $m)"
    else
        FAST=T0
        record "transport/selected" "T0 (no verified variant for $m; Phase 3 path)"
    fi
}

repeats() {  # repeats KEY DIR TOPOLOGY MODEL: REPEATS x REPEAT_POINTS in repeat_<i>/
    local key=$1 dir=$2 topo=$3 model=$4 i p w r n
    for (( i = 1; i <= REPEATS; i++ )); do
        for p in "${REPEAT_LIST[@]}"; do
            IFS=: read -r w r n <<<"$p"
            run_step "$key/repeat_$i/$w" bench run "$topo" --model "$model" \
                --out "$dir/repeat_$i" -w "$w" --rates "$r" --num-prompts "$n"
        done
    done
    bench repeats "$dir/sweep" "$dir"/repeat_* --out "$dir/repeats.csv" | tee "$dir/repeats.txt"
}

sweep_agg() {  # sweep_agg MODEL [repeats]: aggregated DP2 at the Phase 3 rates
    local model=$1 m dir key plan wl
    m=$(short "$model"); dir="$RUN/$m/agg"; key="$m/agg"; plan="$PLAN_DIR/$m/agg/plan.json"
    step "$key: aggregated baseline, 2 data-parallel engines"
    in_budget "$key" || return
    if ! start_engines "$dir" "$AGG" "$model"; then
        record "$key/up" FAIL; stop_engines; return
    fi
    record "$key/up" PASS
    w_args wl
    if [[ -f $plan ]]; then
        cp "$plan" "$dir/plan.json"
        run_step "$key/sweep" bench run "$AGG" --model "$model" --out "$dir/sweep" \
            --plan "$dir/plan.json" "${wl[@]}"
    else
        measure "$key" "$dir" "$AGG" "$model" "$dir/probe" -- "${WORKLOAD_LIST[@]}"
    fi
    [[ ${2:-} == repeats ]] && repeats "$key" "$dir" "$AGG" "$model"
    stop_engines
}

sweep_pd() {  # sweep_pd MODEL [repeats]: 1P1D on the selected transport
    local model=$1 m dir key topo
    m=$(short "$model"); dir="$RUN/$m/pd_$FAST"; key="$m/pd_$FAST"; topo=${VARIANT_TOPO[$FAST]}
    step "$key: 1P1D, transport $FAST ($topo)"
    in_budget "$key" || return
    if ! start_engines "$dir" "$topo" "$model"; then
        record "$key/up" FAIL; stop_engines; return
    fi
    record "$key/up" PASS
    # Phase 3's aggregated capacities, limited by this transport's P/D capacity: the Phase 3
    # P/D rates if capacity is unchanged, more of the aggregated rates if it rose.
    measure "$key" "$dir" "$topo" "$model" "$PLAN_DIR/$m/agg/plan.json" --limit "$dir/probe" \
        -- "${WORKLOAD_LIST[@]}"
    [[ ${2:-} == repeats ]] && repeats "$key" "$dir" "$topo" "$model"
    stop_engines
}

smoke_args() {  # greedy ShareGPT prompts with logprob margins, as an array named $1
    local -n arr=$1
    arr=(--model "$2" --sharegpt "$SHAREGPT" --num-prompts "$EQUIV_PROMPTS"
         --max-tokens "$EQUIV_TOKENS" --logprobs 2 --require-match)
}

record_smoke() {  # record_smoke KEY EXIT_CODE
    case $2 in
        0) record "$1" "MATCH (all prompts)" ;;
        2) record "$1" "MISMATCH (requests ok; see report)" ;;
        *) record "$1" "FAIL (exit $2)" ;;
    esac
}

pd_control() {  # pd_control KEY DIR TOPOLOGY MODEL: P/D vs the prefill instance's output
    local key=$1 dir=$2 topo=$3 model=$4 args
    step "$key: P/D vs aggregated reference ($topo)"
    in_budget "$key" || return
    if start_engines "$dir" "$topo" "$model"; then
        smoke_args args "$model"
        python3 -m pdcluster.pd_smoke --topology "$topo" --reset-cache "${args[@]}" \
            --out "$dir/report.json"
        record_smoke "$key" $?
    else
        record "$key" "FAIL (engines did not start)"
    fi
    stop_engines
}

agg_controls() {  # agg_controls KEY DIR TOPOLOGY MODEL: C1 GPU0 vs GPU1, C2 idle vs loaded
    local key=$1 dir=$2 topo=$3 model=$4 args urls
    step "$key: aggregated GPU0 vs GPU1, idle vs loaded ($topo)"
    in_budget "$key" || return
    if ! start_engines "$dir" "$topo" "$model"; then
        record "$key/C1" "FAIL (engines did not start)"; stop_engines; return
    fi
    mapfile -t urls < <(python3 -c 'import sys
from pdcluster.topology import load_topology
t = load_topology(sys.argv[1])
print(*(t.base_url(i) for i in t.instances), sep="\n")' "$topo")
    smoke_args args "$model"
    python3 -m pdcluster.pd_smoke --a "${urls[0]}" --b "${urls[1]}" --reset-cache "${args[@]}" \
        --out "$dir/C1.json"
    record_smoke "$key/C1" $?
    if [[ -f $dir/C1.json ]] && in_budget "$key/C2"; then
        # constant concurrency against GPU0 (random-token prompts: no shared prefixes with
        # the ShareGPT prompts); bench resets the prefix caches before it starts
        setsid python3 -m pdcluster.bench run "$topo" --model "$model" --target "${urls[0]}" \
            --out "$dir/C2_load" -w "$C2_WORKLOAD" --rates inf --num-prompts "$C2_PROMPTS" \
            --max-concurrency "$C2_CONCURRENCY" --warmup-prompts 0 >"$dir/C2_load.log" 2>&1 &
        BACKGROUND=$!
        sleep "$C2_RAMP_S"
        python3 -m pdcluster.pd_smoke --a-report "$dir/C1.json" --b "${urls[0]}" "${args[@]}" \
            --out "$dir/C2.json"
        local rc=$?
        if kill -0 "$BACKGROUND" 2>/dev/null; then
            record_smoke "$key/C2" "$rc"
        else
            record "$key/C2" "INVALID (load ended before the comparison; see C2_load.log)"
        fi
        stop_background
    fi
    stop_engines
}

controls() {  # controls MODEL: C0, C3, C1/C2, optional C5
    local model=$1 m dir
    m=$(short "$model"); dir="$RUN/$m/equivalence"
    pd_control "$m/equivalence/C0_compiled" "$dir/C0_compiled" "${VARIANT_TOPO[T0]}" "$model"
    pd_control "$m/equivalence/C3_eager" "$dir/C3_eager" "$EAGER" "$model"
    agg_controls "$m/equivalence" "$dir" "$X2" "$model"
    [[ -z ${SKIP_C5:-} ]] && agg_controls "$m/equivalence/C5" "$dir/C5" "$X2_BI" "$model"
}

if [[ -z ${SKIP_PREFLIGHT:-} ]]; then
    step "preflight"
    run_step preflight scripts/preflight.sh "$RUN/preflight.txt"
fi
step "datasets"
run_step datasets bench fetch

if [[ -z ${SKIP_HW:-} ]]; then
    step "5a: hardware ceilings"
    mkdir -p "$RUN/hw"
    { nvidia-smi topo -m; echo; nvidia-smi topo -p2p r; } >"$RUN/hw/topology.txt" 2>&1
    cat "$RUN/hw/topology.txt"
    run_step hw/bandwidth python3 scripts/hw_bandwidth.py --out "$RUN/hw"
fi

if [[ -z ${SKIP_DOWNLOAD:-} ]]; then
    for model in "${MODEL_LIST[@]}"; do
        step "$(short "$model"): download"
        run_step "$(short "$model")/download" download_model "$model"
    done
fi

# vLLM inherits this; UCX then logs which protocol/transport carried each KV transfer.
export UCX_PROTO_INFO=y

first=1
for model in "${MODEL_LIST[@]}"; do
    variants=("${VARIANT_LIST[@]}")
    (( first )) && variants+=("${OPTIONAL_LIST[@]}")
    for v in "${variants[@]}"; do transport_variant "$model" "$v"; done
    (( first )) && select_transport "$model"
    first=0
done

main="${MODEL_LIST[0]}"
sweep_agg "$main" repeats
sweep_pd "$main" repeats
for model in "${MODEL_LIST[@]}"; do controls "$model"; done
for model in "${MODEL_LIST[@]:1}"; do
    sweep_agg "$model"
    sweep_pd "$model"
done

step "analysis"
python3 -m pdcluster.kv_probe analyze "$RUN" --out "$RUN" | tee "$RUN/kv_model.txt"
cat "$RUN"/*/transport/*/transport.txt >"$RUN/transport.txt" 2>/dev/null
cat "$RUN/transport.txt"
sweeps=("$RUN"/*/agg/sweep "$RUN"/*/pd_*/sweep)
for sweep in "${sweeps[@]}"; do
    [[ -d $sweep ]] || continue
    echo "## ${sweep#"$RUN"/}"
    bench summarize "$sweep"
done | tee "$RUN/sweeps.txt"
existing=()
for sweep in "${sweeps[@]}"; do [[ -d $sweep ]] && existing+=("$sweep"); done
(( ${#existing[@]} )) && bench goodput "${existing[@]}" --out "$RUN/goodput" >"$RUN/goodput.log"
mapfile -t reports < <(cd "$RUN" && find . -path '*/equivalence/*' \
    \( -name report.json -o -name 'C[12].json' \) | sort)
(( ${#reports[@]} )) && (cd "$RUN" && python3 -m pdcluster.pd_smoke --summarize "${reports[@]}") \
    | tee "$RUN/equivalence.txt"

finish_session "$SESSION"
