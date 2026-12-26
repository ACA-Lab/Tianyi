#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH="$runtime/qwen-edit-sdpa:$runtime/diffusers-0.41:$runtime/accelerate-1.15:$runtime/transformers-5.8:$runtime/peft-0.21"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.kontext_chinese_ink.infer "$@"
