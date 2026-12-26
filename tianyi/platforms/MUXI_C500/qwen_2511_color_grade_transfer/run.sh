#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/qwen-edit:/opt/tianyi/accelerate-1.15:/opt/tianyi/tokenizers-0.22.1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.qwen_2511_color_grade_transfer.infer "$@"
