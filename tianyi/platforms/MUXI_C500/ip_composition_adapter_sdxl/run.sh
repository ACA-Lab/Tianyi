#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/transformers-4.51:/opt/tianyi/diffusers-0.36
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ip_composition_adapter_sdxl.infer "$@"
