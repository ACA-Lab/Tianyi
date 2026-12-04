#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-hunyuan-video-fp8 \
    python -m torch.distributed.run --standalone --nproc_per_node=2 \
    -m tianyi.models.hunyuan_video_fp8.infer "$@"
