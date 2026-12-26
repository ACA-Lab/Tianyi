#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/tianyi/ltx23-crt
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/av-17.1:/opt/tianyi/transformers-4.51:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ltx23_crt_animation.infer "$@"
