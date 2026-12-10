#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/tianyi/comfy-ltx098
export TIANYI_MUXI_PYTHONPATH="$TIANYI_COMFY_ROOT:$TIANYI_COMFY_ROOT/deps:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui:/opt/tianyi/ltx23"
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ltx_video_098_13b_distilled.infer "$@"
