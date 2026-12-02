#!/usr/bin/env bash
set -eu

profile=$1
shift
root=$(cd "$(dirname "$0")/.." && pwd)
# Both official CUDA 11.7 judges share the same image. VBench uses its pinned timm.
judge_env=()
case "$profile" in
    a100-cu117-eval) profile=a100-cu117 ;;
    a100-cu117-vbench)
        profile=a100-cu117
        judge_env=(-e PATH=/opt/vbench/bin:/usr/local/bin:/usr/local/sbin:/usr/sbin:/usr/bin:/sbin:/bin
                   -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                   -e OPENBLAS_NUM_THREADS=8 -e OPENCV_FOR_THREADS_NUM=8)
        ;;
esac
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

exec docker run --rm --gpus "\"device=${GPU_ID:-0}\"" \
    "${judge_env[@]}" -e HF_ENDPOINT -e HF_HUB_OFFLINE \
    -v "$root:/workspace" -w /workspace \
    -v "${TIANYI_OUTPUT_DIR:-$root/outputs}:/outputs" \
    -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
    -v "${TORCH_HOME:-$HOME/.cache/torch}:/root/.cache/torch" \
    "$image" "$@"
