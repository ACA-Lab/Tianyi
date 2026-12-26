#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.38:/opt/tianyi/quanto
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.firered_image_edit_1_1.infer "$@"
