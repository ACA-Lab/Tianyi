#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=4
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.40:/opt/tianyi/diffusers-0.40-deps:/opt/tianyi/transformers-5.8
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.longcat_image_edit_turbo.infer "$@"
