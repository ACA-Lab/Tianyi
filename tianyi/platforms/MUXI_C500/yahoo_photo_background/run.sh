#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=6
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/torch-2.6-cpu:/opt/tianyi/yahoo-background \
    "$root/scripts/run_muxic500.sh" --cpu -m tianyi.models.yahoo_photo_background.prepare "$@"
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/yahoo-edit:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/accelerate-1.13:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.yahoo_photo_background.infer "$@"
