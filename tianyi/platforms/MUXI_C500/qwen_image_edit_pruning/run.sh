#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.41:/opt/tianyi/accelerate-1.15:/opt/tianyi/transformers-5.8:/opt/tianyi/peft-0.21
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.qwen_image_edit_pruning.infer "$@"
