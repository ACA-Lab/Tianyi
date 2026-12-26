#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
cache=${HF_HOME:-"$HOME/.cache/huggingface"}
image=${TIANYI_MUXI_IMAGE:-tianyi:muxic500}
runtime=()
if [ -n "${TIANYI_ASSET_DIR:-}" ]; then
    runtime+=(--volume "$TIANYI_ASSET_DIR:/assets:ro")
fi
if [ -n "${TIANYI_MUXI_PYTHONPATH:-}" ]; then
    runtime+=(--env "PYTHONPATH=$TIANYI_MUXI_PYTHONPATH")
fi
if [ -n "${TIANYI_MUXI_FA_VERSION:-}" ]; then
    runtime+=(--env "FA_VERSION=$TIANYI_MUXI_FA_VERSION")
fi
if [ -n "${TIANYI_COMFY_ROOT:-}" ]; then
    runtime+=(--env TIANYI_COMFY_ROOT --env TMPDIR=/outputs)
fi

if [ "${1:-}" = --cpu ]; then
    shift
elif [ -n "${MUXI_RENDER_DEVICES:-}" ]; then
    IFS=, read -r -a renders <<< "$MUXI_RENDER_DEVICES"
    ordinals=()
    runtime+=(--device /dev/mxcd)
    for render in "${renders[@]}"; do
        runtime+=(--device "$render")
        for card in /sys/class/drm/"${render##*/}"/device/drm/card[0-9]*; do
            node=/dev/dri/${card##*/}
            if [ -c "$node" ]; then
                runtime+=(--device "$node")
            fi
        done
        ordinals+=("${#ordinals[@]}")
    done
    visible=$(IFS=,; echo "${ordinals[*]}")
    runtime+=(--env "MACA_VISIBLE_DEVICES=$visible" --env "CUDA_VISIBLE_DEVICES=$visible")
else
    runtime+=(
        --device /dev/mxcd
        --device "${MUXI_RENDER_DEVICE:?Set MUXI_RENDER_DEVICE to the allocated render node}"
    )
    if [ -n "${MUXI_SECOND_RENDER_DEVICE:-}" ]; then
        runtime+=(--device "$MUXI_SECOND_RENDER_DEVICE" --env MACA_VISIBLE_DEVICES=0,1)
    fi
fi
runtime+=(
    --volume /opt/maca-3.5.3:/opt/maca:ro
    --volume /opt/mxdriver:/opt/mxdriver:ro
    --volume /opt/muxi-runtime/cu-bridge-3.5.3.18:/bridge:ro
    --env MACA_PATH=/opt/maca
    --env LD_LIBRARY_PATH=/bridge:/opt/mxdriver/lib:/opt/maca/lib:/opt/maca/mxgpu_llvm/lib:/opt/maca/ompi/lib
)

entrypoint=/usr/bin/python3
if [ "${1:-}" = --bash ]; then
    entrypoint=/bin/bash
    shift
else
    set -- -B "$@"
fi

mkdir -p "$outputs" "$cache"
exec docker run --rm --shm-size "${TIANYI_MUXI_SHM_SIZE:-8g}" "${runtime[@]}" \
    --volume "$root:/workspace:ro" --workdir /workspace \
    --volume "$outputs:/outputs" --volume "$cache:/hf" --env HF_HOME=/hf --env HF_ENDPOINT --env HF_TOKEN --env HF_HUB_OFFLINE \
    --env DISABLE_PYTORCH_USE_FLASHATTN --env MCDNN_USE_DETERMINISTIC_ALGO \
    --env PYTORCH_ENABLE_SAME_RAND_A100 --env MACA_MPS_MODE --env PYTORCH_CONFIG_STREAM_POOLS \
    --env TORCH_HOME=/hf/torch --env "OMP_NUM_THREADS=${TIANYI_MUXI_OMP_NUM_THREADS:-4}" \
    --entrypoint "$entrypoint" "$image" "$@"
