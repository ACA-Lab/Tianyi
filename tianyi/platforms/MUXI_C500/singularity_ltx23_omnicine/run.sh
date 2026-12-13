#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/av-17.1:/opt/tianyi/transformers-4.57:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
export TIANYI_MUXI_SHM_SIZE=12g
export TIANYI_MUXI_OMP_NUM_THREADS=1
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.singularity_ltx23_omnicine.infer "$@"
