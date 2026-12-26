#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/longcat-avatar/deps:/opt/tianyi/transformers-4.57:/opt/tianyi/diffusers-0.35:/opt/tianyi/humo/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.longcat_avatar_mlx.infer "$@"
