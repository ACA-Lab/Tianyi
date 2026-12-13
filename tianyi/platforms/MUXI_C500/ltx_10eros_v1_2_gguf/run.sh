#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/gguf-0.19:/opt/tianyi/av-17.1:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_SHM_SIZE=20g
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ltx_10eros_v1_2_gguf.infer "$@"
