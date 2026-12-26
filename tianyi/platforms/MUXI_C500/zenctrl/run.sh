#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/zenctrl:/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.35:/opt/tianyi/transformers-4.53:/opt/tianyi/peft-0.19:/opt/tianyi/stream-diffvsr/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.zenctrl.infer "$@"
