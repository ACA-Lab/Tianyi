#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runner="$root/scripts/run_muxic500.sh"
outputs=${TIANYI_OUTPUT_DIR:-"$root/outputs"}
mkdir -p "$outputs"
work=$(mktemp -d "$outputs/.yarn.XXXXXXXX")
trap 'rm -f "$work/t5.pt"; rmdir "$work"' EXIT

TIANYI_MUXI_PYTHONPATH=/opt/tianyi/torch-2.6-cpu:/assets:/opt/tianyi/transformers-4.57 \
TIANYI_MUXI_OMP_NUM_THREADS=16 \
    "$runner" --cpu -m tianyi.platforms.MUXI_C500.flux_yarn_art.encode \
    "/outputs/${work##*/}/t5.pt" "$@"

export PYTORCH_ENABLE_SAME_RAND_A100=1
export MCDNN_USE_DETERMINISTIC_ALGO=1
export TIANYI_ASSET_DIR="$work"
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/transformers-5.8:/opt/tianyi/accelerate-1.15
"$runner" -m tianyi.platforms.MUXI_C500.flux_yarn_art.infer "$@"
