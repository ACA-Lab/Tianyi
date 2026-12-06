#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
cache=${HF_HOME:-"$HOME/.cache/huggingface"}
image=${TIANYI_MUXI_IMAGE:-tianyi:muxic500}
mounts=()
if [ -n "${TIANYI_ASSET_DIR:-}" ]; then
    mounts+=(--volume "$TIANYI_ASSET_DIR:/assets:ro")
fi

runtime=()
if [ "${1:-}" = --cpu ]; then
    shift
else
    runtime=(
        --device /dev/mxcd
        --device "${MUXI_RENDER_DEVICE:?Set MUXI_RENDER_DEVICE to the allocated render node}"
        --volume "${MUXI_MACA_DIR:-/opt/maca-3.5.3}:/opt/maca:ro"
        --volume "${MUXI_DRIVER_DIR:-/opt/mxdriver}:/opt/mxdriver:ro"
        --volume "${MUXI_CUDA_BRIDGE_DIR:-/opt/muxi-runtime/cu-bridge-3.5.3.18}:/bridge:ro"
        --env MACA_PATH=/opt/maca
        --env LD_LIBRARY_PATH=/bridge:/opt/mxdriver/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib
    )
fi

mkdir -p "$outputs" "$cache"
exec docker run --rm --shm-size 8g "${runtime[@]}" "${mounts[@]}" \
    --volume "$root:/workspace:ro" --workdir /workspace \
    --volume "$outputs:/outputs" --volume "$cache:/hf" --env HF_HOME=/hf \
    --env OMP_NUM_THREADS=4 --entrypoint /usr/bin/python3 "$image" -B "$@"
