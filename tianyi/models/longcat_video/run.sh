#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-longcat-video python -m torch.distributed.run \
    --standalone --nproc-per-node=2 -m tianyi.models.longcat_video.infer "$@"
