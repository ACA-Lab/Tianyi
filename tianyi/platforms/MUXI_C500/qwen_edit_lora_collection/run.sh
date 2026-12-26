#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
: "${MUXI_SECOND_RENDER_DEVICE:?Set MUXI_SECOND_RENDER_DEVICE to the second allocated render node}"
export MUXI_SECOND_RENDER_DEVICE
export TIANYI_MUXI_OMP_NUM_THREADS=6
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.13
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.qwen_edit_lora_collection.infer "$@"
