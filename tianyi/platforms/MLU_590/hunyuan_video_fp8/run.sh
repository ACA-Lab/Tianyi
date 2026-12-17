#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuan-video-fp8-tp2 \
    -m torch.distributed.run --master-addr=127.0.0.1 --nproc-per-node=2 \
    -m tianyi.platforms.MLU_590.hunyuan_video_fp8.infer "$@"
