#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/comfyui-0.37:/opt/tianyi/mapanything/deps \
    "$root/scripts/run_muxic500.sh" --cpu -m tianyi.models.rmbg2_masks.prepare "$@"

export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/lcm-sdxl:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36:/opt/tianyi/imgedit-judge
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ecomxl_controlnet_inpaint.infer "$@"
