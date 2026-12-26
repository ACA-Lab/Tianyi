#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
: "${MUXI_SECOND_RENDER_DEVICE:?Set MUXI_SECOND_RENDER_DEVICE to the second allocated render node}"
export MUXI_SECOND_RENDER_DEVICE
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/windowseat:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.35:/opt/tianyi/peft-0.19:/opt/tianyi/transformers-4.57:/opt/tianyi/gigatime/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.windowseat.infer "$@"
