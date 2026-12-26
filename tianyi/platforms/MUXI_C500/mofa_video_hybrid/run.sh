#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
mofa=/opt/tianyi/mofa-hybrid
export TIANYI_MUXI_PYTHONPATH="$mofa:$mofa/sadtalker_video2pose:$mofa/deps"
export TIANYI_MUXI_OMP_NUM_THREADS=8
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.mofa_video_hybrid.infer "$@"
