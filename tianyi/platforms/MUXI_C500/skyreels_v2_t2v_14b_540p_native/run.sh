#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/skyreels:/opt/tianyi/skyreels-df-usp:/opt/tianyi/accelerate-1.13:/opt/tianyi/pyramid-sd3:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/vace-preview:/opt/tianyi/imgedit-judge
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.skyreels_v2_t2v_14b_540p_native.infer "$@"
