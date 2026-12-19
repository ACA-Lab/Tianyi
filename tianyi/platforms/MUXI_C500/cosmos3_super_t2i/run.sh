#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/cosmos-predict2:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.15:/opt/tianyi/pixart-caption:/opt/tianyi/clean-fid
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cosmos3_super_t2i.infer "$@"
