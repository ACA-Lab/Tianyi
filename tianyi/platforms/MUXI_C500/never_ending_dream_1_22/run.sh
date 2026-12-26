#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
unset PYTORCH_ENABLE_SAME_RAND_A100
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/qwen-edit-sdpa:/opt/tianyi/diffusers-0.36:/opt/tianyi/transformers-4.51:/opt/tianyi/lcm-sdxl:/opt/tianyi/comfyui
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.never_ending_dream_1_22.infer "$@"
