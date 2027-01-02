#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_ASSET_DIR="${TIANYI_ASSET_DIR:-$root/outputs}"
export MCDNN_USE_DETERMINISTIC_ALGO=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/spandrel042
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ambientmix.infer "$@"
