#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/accelerate-1.15:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.38
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.qwen_edit_anything_to_real.infer "$@"
