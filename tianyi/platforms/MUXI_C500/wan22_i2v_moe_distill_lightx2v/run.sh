#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/lightx2v-wan22-runtime:/opt/tianyi/lightx2v:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.38
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan22_i2v_moe_distill_lightx2v.infer "$@"
