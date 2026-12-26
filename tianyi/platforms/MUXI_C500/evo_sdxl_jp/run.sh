#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.37:/opt/tianyi/qwen-edit:/opt/tianyi/pixart-caption
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.evo_sdxl_jp.infer "$@"
