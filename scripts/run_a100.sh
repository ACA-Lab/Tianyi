#!/usr/bin/env bash
set -eu

profile=$1
shift
root=$(cd "$(dirname "$0")/.." && pwd)
runtime_env=()
python310_required=false
system_path=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
case "$profile" in
    a100-cu117-eval) profile=a100-cu117 ;;
    a100-cu117-vbench)
        profile=a100-cu117
        runtime_env=(-e PATH="/opt/vbench/bin:$system_path" -e OMP_NUM_THREADS=8 -e MKL_NUM_THREADS=8
                     -e OPENBLAS_NUM_THREADS=8 -e OPENCV_FOR_THREADS_NUM=8)
        ;;
    a100-cu124-py310|a100-cu124-imgedit-eval|a100-cu124-ltx)
        python310_required=true
        bin=/opt/python310/bin
        case "$profile" in
            a100-cu124-ltx) bin="/opt/comfy/bin:$bin" ;;
            a100-cu124-imgedit-eval) runtime_env=(-e PYTHONPATH=/opt/tianyi/flash-attn) ;;
        esac
        runtime_env+=(-e PATH="$bin:$system_path")
        profile=a100-cu124
        ;;
esac
image="tianyi:$profile"
# A previously published a100-cu124 image contains only the Python 3.8 runtime.
python310=$(docker image inspect -f '{{ with .Config.Labels }}{{ index . "io.github.aca-lab.tianyi.python310" }}{{ end }}' "$image" 2>/dev/null || echo missing)
if [[ "$python310" == missing || ( "$python310_required" == true && "$python310" != 3.10.21 ) ]]; then
    docker build -f "$root/dockerfiles/Dockerfile_${profile//-/_}" -t "$image" "$root/dockerfiles" >&2
fi

# Docker parses --gpus as CSV. Quote its device field so 0,1 remains one list.
exec docker run --rm --gpus "\"device=${GPU_ID:-0}\"" \
    "${runtime_env[@]}" -e HF_ENDPOINT -e HF_HUB_OFFLINE \
    -v "$root:/workspace" -w /workspace \
    -v "${TIANYI_OUTPUT_DIR:-$root/outputs}:/outputs" \
    -v "${HF_HOME:-$HOME/.cache/huggingface}:/root/.cache/huggingface" \
    -v "${TORCH_HOME:-$HOME/.cache/torch}:/root/.cache/torch" \
    "$image" "$@"
