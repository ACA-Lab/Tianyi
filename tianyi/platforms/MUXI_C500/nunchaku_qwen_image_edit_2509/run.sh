#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/imgedit-judge:/opt/tianyi/nunchaku-c500/deps:/opt/tianyi/diffusers-0.37:/opt/tianyi/accelerate-1.13:/opt/tianyi/transformers-5.8
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.nunchaku_qwen_image_edit_2509.infer "$@"
