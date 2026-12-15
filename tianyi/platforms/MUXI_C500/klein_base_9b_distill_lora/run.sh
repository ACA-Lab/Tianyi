#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=6
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/accelerate-1.15:/opt/tianyi/qwen-edit
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.klein_base_9b_distill_lora.infer "$@"
