#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/workspace:/opt/tianyi/imgedit-judge:/opt/tianyi/longcat-video
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_SHM_SIZE=16g
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" -m torch.distributed.run --standalone --nproc-per-node=1 \
    -m tianyi.platforms.MUXI_C500.longcat_video.infer "$@"
