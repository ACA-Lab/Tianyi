#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH="$runtime/qwen-edit-sdpa:$runtime/pyramid-sd3:$runtime/diffusers-0.36:$runtime/accelerate-1.13:$runtime/transformers-4.51:$runtime/pixart-caption"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.chronoedit_14b_upscaler.infer "$@"
