#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/cosmos-predict2:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.57:/opt/tianyi/vace-preview:/opt/tianyi/pixart-caption:/opt/tianyi/clean-fid
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cosmos_predict2_14b_i2v.infer "$@"
