#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_COMFY_ROOT=/opt/ComfyUI-v0.37.0
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/comfyui-v0.37.0:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui:/opt/tianyi/ltx23
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan_13b_motion_helper.infer "$@"
