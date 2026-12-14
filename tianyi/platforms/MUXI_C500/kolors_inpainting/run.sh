#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runner="$root/scripts/run_muxic500.sh"
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=4
TIANYI_MUXI_PYTHONPATH=/opt/tianyi/torch-2.6-cpu:/opt/tianyi/transformers-4.57:/opt/tianyi/mapanything/deps:/opt/tianyi/diffree/deps \
    "$runner" --cpu -m tianyi.platforms.MUXI_C500.kolors_inpainting.prepare "$@"
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/kolors-faceid-plus:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36
exec "$runner" -m tianyi.platforms.MUXI_C500.kolors_inpainting.infer "$@"
