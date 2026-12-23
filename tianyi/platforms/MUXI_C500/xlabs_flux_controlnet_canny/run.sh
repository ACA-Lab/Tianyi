#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/xflux:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/httpx-0.28
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
export PYTORCH_ENABLE_SAME_RAND_A100=1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.xlabs_flux_controlnet_canny.infer "$@"
