#!/usr/bin/env bash
set -eu

profile=$1
shift
root=$(cd "$(dirname "$0")/.." && pwd)
image="tianyi:$profile"
if ! docker image inspect "$image" >/dev/null 2>&1; then
    dockerfile="Dockerfile_${profile//-/_}"
    target=()
    case "$profile" in
        a100-cu124-py310) target=(--target inference) ;;
        a100-cu124-imgedit-eval)
            dockerfile=Dockerfile_a100_cu124_py310
            target=(--target imgedit_eval)
            ;;
    esac
    docker build "${target[@]}" -f "$root/dockerfiles/$dockerfile" -t "$image" "$root/dockerfiles" >&2
fi

exec docker run --rm --gpus "device=${GPU_ID:-0}" \
    -e HF_ENDPOINT -e HF_HUB_OFFLINE \
    -v "$root:/workspace" -w /workspace \
    -v "${TIANYI_OUTPUT_DIR:-$root/outputs}:/outputs" \
    -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
    -v "${TORCH_HOME:-$HOME/.cache/torch}:/root/.cache/torch" \
    "$image" "$@"
