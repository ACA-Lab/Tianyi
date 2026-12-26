#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
runtime=/opt/tianyi
export TIANYI_MUXI_PYTHONPATH="$runtime/qwen-edit-sdpa:$runtime/pyramid-sd3:$runtime/diffusers-0.36:$runtime/accelerate-1.13:$runtime/transformers-4.51"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan22_unifiedreward_flex.infer "$@"
