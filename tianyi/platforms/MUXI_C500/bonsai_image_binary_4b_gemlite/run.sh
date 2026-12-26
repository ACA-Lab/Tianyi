#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH=/workspace/tianyi/platforms/MUXI_C500/bonsai_image_ternary_4b_gemlite:/opt/tianyi/bonsai:/opt/tianyi/diffusers-0.38:/opt/tianyi/transformers-4.57
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.bonsai_image_binary_4b_gemlite.infer "$@"
