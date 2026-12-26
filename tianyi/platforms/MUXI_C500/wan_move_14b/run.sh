#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/wan-move:/opt/tianyi/vace-preview:/opt/tianyi/diffusers-0.35:/opt/tianyi/stream-diffvsr/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/peft-0.19
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan_move_14b.infer "$@"
