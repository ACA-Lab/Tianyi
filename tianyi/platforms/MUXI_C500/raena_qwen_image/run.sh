#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/tianyi/raena-comfy
export TIANYI_MUXI_PYTHONPATH="$TIANYI_COMFY_ROOT/deps:/opt/tianyi/comfyui:/opt/tianyi/comfyui-0.37"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.raena_qwen_image.infer "$@"
