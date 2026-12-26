#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
wan=/opt/tianyi/wan22-animate
export TIANYI_MUXI_PYTHONPATH="$wan:$wan/deps:$wan/wan/modules/animate/preprocess:/opt/tianyi/vace-preview:/opt/tianyi/humo/deps"
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_SHM_SIZE=16g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.wan22_animate.infer "$@"
