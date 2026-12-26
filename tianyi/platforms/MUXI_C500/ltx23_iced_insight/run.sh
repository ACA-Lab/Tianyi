#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/ltx-iced-insight:/opt/tianyi/ltx-iced-insight/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/accelerate-1.15:/opt/tianyi/comfyui-0.37
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.ltx23_iced_insight.infer "$@"
