#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_SHM_SIZE=12g
export PYTORCH_ENABLE_SAME_RAND_A100=1
deps=/opt/tianyi/diffusers-0.38:/opt/tianyi/accelerate-1.15:/opt/tianyi/transformers-4.57
TIANYI_MUXI_PYTHONPATH="/opt/tianyi/ovedrive:$deps" \
    "$root/scripts/run_muxic500.sh" --cpu -m tianyi.platforms.MUXI_C500.fastmochi_nf4.prepare
export TIANYI_MUXI_PYTHONPATH="/opt/tianyi/qwen-edit-sdpa:$deps"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.fastmochi_nf4.infer "$@"
