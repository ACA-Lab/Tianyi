#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/comfyui-0.37:/opt/tianyi/mapanything/deps \
    "$root/scripts/run_muxic500.sh" --cpu -m tianyi.models.rmbg2_masks.prepare "$@"

export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH="$TIANYI_COMFY_ROOT:/opt/tianyi/flex2:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.flex2_preview_inpaint.infer "$@"
