#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH="$runtime/qwen-edit-sdpa:$runtime/wan22-dual-lora:$runtime/diffusers-0.36:$runtime/transformers-4.51:$runtime/httpx-0.28"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.aisha_wan22_doggy_style.infer "$@"
