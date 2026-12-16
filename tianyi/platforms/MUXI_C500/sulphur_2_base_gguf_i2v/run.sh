#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/tianyi/sulphur-q4/ComfyUI
export TIANYI_MUXI_PYTHONPATH=/workspace/tianyi/platforms/MUXI_C500/sulphur_2_base_gguf_i2v:/opt/tianyi/av-17.1:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_SHM_SIZE=20g
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.sulphur_2_base_gguf_i2v.infer "$@"
