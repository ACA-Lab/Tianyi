#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASSET_DIR="${TIANYI_ASSET_DIR:-$root/outputs}"
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.t2i_adapter_zoe_sdxl.infer "$@"
