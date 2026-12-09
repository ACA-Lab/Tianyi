#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/workspace/tianyi/platforms/MUXI_C500/ltx_audio_reactive:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ltx_audio_reactive.infer "$@"
