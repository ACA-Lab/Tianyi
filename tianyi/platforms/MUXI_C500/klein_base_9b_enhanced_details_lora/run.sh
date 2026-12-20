#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.39-stock:/opt/tianyi/accelerate-1.15:/opt/tianyi/qwen-edit:/opt/tianyi/imgedit-judge
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.klein_base_9b_enhanced_details_lora.infer "$@"
