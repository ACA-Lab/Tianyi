#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runner="$root/scripts/run_muxic500.sh"
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
mkdir -p "$outputs"
work=$(mktemp -d "$outputs/.isometric.XXXXXXXX")
trap 'rm -f "$work/t5.pt"; rmdir "$work"' EXIT

TIANYI_MUXI_PYTHONPATH=/opt/tianyi/torch-2.6-cpu:/opt/tianyi/transformers-4.51 \
TIANYI_MUXI_OMP_NUM_THREADS=16 \
    "$runner" --cpu -m tianyi.platforms.MUXI_C500._flux_t5 flux_isometric_skeumorphic \
    "/outputs/${work##*/}/t5.pt" "$@"

unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_ASSET_DIR="$work"
export MCDNN_USE_DETERMINISTIC_ALGO=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.37:/opt/tianyi/peft-0.19:/opt/tianyi/transformers-4.51:/opt/tianyi/lcm-sdxl
"$runner" -m tianyi.platforms.MUXI_C500.flux_isometric_skeumorphic.infer "$@"
