#!/usr/bin/env bash
# The `vllm` CLI where vLLM is not installed (local development), from vLLM's CPU image of the
# pinned release; its `vllm bench` code is the same as in the GPU image.
#   scripts/vllm_cpu.sh bench serve --base-url http://127.0.0.1:8000 --model ... [args]
#   scripts/vllm_cpu.sh bench sweep plot runs/bench/SWEEP --curve-by mode
#   VLLM_CPU_ENTRYPOINT=python3 scripts/vllm_cpu.sh -m pdcluster.kv_probe plot runs/X --out X.png
# The last form runs the repo's own tools with the image's Python (it has matplotlib); src/ is on
# PYTHONPATH. The repo is mounted at its own path, so paths inside it work unchanged. --result-dir and
# --dataset-path are made absolute and their directories mounted too, wherever they are.
# A loopback --base-url is rewritten to host.docker.internal: with Docker Desktop, containers
# reach services running in WSL that way (not via --network host).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# shellcheck source=../configs/versions.env
source "$ROOT/configs/versions.env"

args=()
mounts=(-v "$ROOT:$ROOT")
prev=""
for arg in "$@"; do
    case $prev in
        --base-url)
            arg=${arg/\/\/127.0.0.1:/\/\/host.docker.internal:}
            arg=${arg/\/\/localhost:/\/\/host.docker.internal:}
            ;;
        --result-dir)
            arg=$(realpath -m "$arg")
            mkdir -p "$arg"
            mounts+=(-v "$arg:$arg")
            ;;
        --dataset-path)
            arg=$(realpath -m "$arg")
            mounts+=(-v "$(dirname "$arg"):$(dirname "$arg"):ro")
            ;;
    esac
    args+=("$arg")
    prev=$arg
done

hf_cache="${HF_HOME:-$HOME/.cache/huggingface}"
mkdir -p "$hf_cache"
exec docker run --rm --add-host host.docker.internal:host-gateway \
    --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_HOME=/hf -v "$hf_cache:/hf" \
    ${HF_TOKEN:+-e HF_TOKEN} -e VLLM_NO_USAGE_STATS=1 -e DO_NOT_TRACK=1 \
    "${mounts[@]}" -w "$ROOT" -e PYTHONPATH="$ROOT/src" \
    --entrypoint "${VLLM_CPU_ENTRYPOINT:-vllm}" "$VLLM_CPU_IMAGE" "${args[@]}"
