#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100 DISABLE_PYTORCH_USE_FLASHATTN
export TIANYI_COMFY_ROOT=/opt/ComfyUI-0.37
export TIANYI_MUXI_OMP_NUM_THREADS=6
runtime=/opt/tianyi
export TIANYI_MUXI_PYTHONPATH="$runtime/bindweave/deps:$runtime/qwen-edit-sdpa:$runtime/pillow-12.3:$runtime/accelerate-1.13:$runtime/diffusers-0.36:$runtime/gguf-0.17:$runtime/pixart-caption:$runtime/transformers-4.51:$runtime/ltx23:$runtime/comfyui-0.37:$runtime/comfyui:$runtime/wan21-wrapper-runtime:$runtime/imgedit-judge"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.bindweave.infer "$@"
