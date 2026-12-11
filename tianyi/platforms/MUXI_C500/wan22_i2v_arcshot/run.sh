#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/ComfyUI-0.37:/opt/tianyi/av-17.1:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
exec "$root/scripts/run_muxic500.sh" --bash -c 'PATH=/opt/tianyi/ffmpeg44/bin:$PATH exec python3 -B "$@"' \
    bash -m tianyi.platforms.MUXI_C500.wan22_i2v_arcshot.infer "$@"
