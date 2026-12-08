#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/xverse:/opt/tianyi/peft-0.19:/opt/tianyi/xverse/deps:/opt/tianyi/video-as-prompt/diffusers/src:/opt/tianyi/quanto:/opt/tianyi/transformers-4.57
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.xverse.infer "$@"
