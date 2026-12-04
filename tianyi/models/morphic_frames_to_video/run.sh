#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
GPU_ID=${GPU_ID:-0,1,2,3} exec "$root/scripts/run_a100.sh" a100-cu124-morphic-frames-to-video \
    python -m torch.distributed.run --standalone --nproc_per_node=4 --module tianyi.models.morphic_frames_to_video.infer "$@"
