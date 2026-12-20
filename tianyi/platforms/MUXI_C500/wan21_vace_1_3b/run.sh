#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100 DISABLE_PYTORCH_USE_FLASHATTN
export TIANYI_MUXI_OMP_NUM_THREADS=6
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/ltx23:/opt/tianyi/pixart-caption
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan21_vace_1_3b.infer "$@"
