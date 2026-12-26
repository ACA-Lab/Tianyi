#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH="$runtime/hidream-o1/transformers-4.57.3:$runtime/bernini/transformers-4.57.3:$runtime/diffusers-0.36:$runtime/transformers-4.57:$runtime/accelerate-1.13:$runtime/peft-0.21:$runtime/wam"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.hidream_o1_image.infer "$@"
