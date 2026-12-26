#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/av-17.1:/opt/tianyi/transformers-4.57:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ltx23_googlyeyes.infer "$@"
