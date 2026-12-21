#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --morphic-frames-to-video \
    -m torch.distributed.run --standalone --nproc-per-node=4 \
    --module tianyi.platforms.MLU_590.morphic_frames_to_video.infer "$@"
