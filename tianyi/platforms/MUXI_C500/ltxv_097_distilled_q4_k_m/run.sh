#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/ltx097-dev/deps:/opt/tianyi/gguf-0.19:/opt/tianyi/anyflow/deps:/opt/tianyi/av-17.1:/opt/tianyi/comfyui-0.37:/opt/tianyi/comfyui
export TIANYI_MUXI_OMP_NUM_THREADS=6
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ltxv_097_distilled_q4_k_m.infer "$@"
