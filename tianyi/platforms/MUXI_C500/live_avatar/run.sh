#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/live-avatar:/opt/tianyi/peft-0.19:/opt/tianyi/transformers-4.57:/opt/tianyi/vace-preview:/opt/tianyi/humo/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.live_avatar.infer "$@"
