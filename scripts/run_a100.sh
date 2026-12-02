#!/usr/bin/env bash
set -eu

profile=$1
shift
root=$(cd "$(dirname "$0")/.." && pwd)
image="tianyi:$profile"
if ! docker image inspect "$image" >/dev/null 2>&1; then
    docker build -f "$root/dockerfiles/Dockerfile_${profile//-/_}" -t "$image" "$root/dockerfiles" >&2
fi

exec docker run --rm --gpus "device=${GPU_ID:-0}" \
    -e HF_ENDPOINT -e HF_HUB_OFFLINE \
    -v "$root:/workspace" -w /workspace \
    -v "${TIANYI_OUTPUT_DIR:-$root/outputs}:/outputs" \
    -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
    -v "${TORCH_HOME:-$HOME/.cache/torch}:/root/.cache/torch" \
    "$image" "$@"
