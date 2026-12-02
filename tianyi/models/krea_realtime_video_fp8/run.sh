#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a person swimming in ocean' --seed 42 --output /outputs/krea_realtime_video_fp8/sample.mp4
fi
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-py310 env PYTHONPATH=/opt/krea KREA_TEXT_DEVICE=cuda:1 python -m tianyi.models.krea_realtime_video_fp8.infer "$@"
