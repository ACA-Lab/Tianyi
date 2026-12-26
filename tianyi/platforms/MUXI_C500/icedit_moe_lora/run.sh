#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_OMP_NUM_THREADS=4
export TIANYI_MUXI_PYTHONPATH="$runtime/qwen-edit-sdpa:$runtime/icedit/icedit:$runtime/transformers-4.51"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.icedit_moe_lora.infer "$@"
