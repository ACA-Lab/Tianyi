#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/brickgpt/src:/opt/tianyi/transformers-4.51:/opt/tianyi/lcm-sdxl:/opt/tianyi/qwen-edit-sdpa
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.brickgpt.infer "$@"
