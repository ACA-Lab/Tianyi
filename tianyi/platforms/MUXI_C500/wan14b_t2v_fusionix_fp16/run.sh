#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui:/opt/tianyi/vace-preview
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan14b_t2v_fusionix_fp16.infer "$@"
