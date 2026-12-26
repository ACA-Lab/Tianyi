#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI-v0.37.0
export TIANYI_MUXI_SHM_SIZE=16g
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/gguf-0.19:/opt/tianyi/av-17.1:/opt/tianyi/comfyui-v0.37.0:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.vantage_ltx2_dev_q4.infer "$@"
