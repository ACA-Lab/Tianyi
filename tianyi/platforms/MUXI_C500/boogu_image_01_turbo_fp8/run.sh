#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/boogu:/opt/tianyi/diffusers-0.36:/opt/tianyi/boogu-fp8
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.boogu_image_01_turbo_fp8.infer "$@"
