#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH="$runtime/diffusers-0.35:$runtime/peft-0.19:$runtime/transformers-4.57:$runtime/accelerate-1.15"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.glittering_portrait_kontext_lora.infer "$@"
