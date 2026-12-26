#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=4
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/step1x-preview/src:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.15:/opt/tianyi/diffusers-0.38
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.step1x_edit_v1p2_preview.infer "$@"
