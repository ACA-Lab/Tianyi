#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
export DISABLE_PYTORCH_USE_FLASHATTN=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/deepgen:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-5.8
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.deepgen_image_edit.infer "$@"
