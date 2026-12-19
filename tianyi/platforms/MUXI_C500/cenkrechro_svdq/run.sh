#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100 DISABLE_PYTORCH_USE_FLASHATTN
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35:/opt/tianyi/peft-0.19:/opt/tianyi/accelerate-1.13:/opt/tianyi/transformers-4.57:/opt/tianyi/imgedit-judge
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.cenkrechro_svdq.infer "$@"
