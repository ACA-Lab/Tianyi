#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/storymaker:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.57:/opt/tianyi/hunyuanportrait/deps:/opt/tianyi/insightface:/opt/tianyi/da3:/opt/tianyi/hairfastgan/deps
export TIANYI_MUXI_OMP_NUM_THREADS=8
export MACA_MPS_MODE=1 PYTORCH_CONFIG_STREAM_POOLS=1,1,1
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.storymaker.infer "$@"
