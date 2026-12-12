#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/voyager:/opt/tianyi/voyager/deps:/opt/tianyi/ltx23
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export IMAGEIO_FFMPEG_EXE=/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
    exec python3 -B -m tianyi.platforms.MUXI_C500.hunyuanworld_voyager.infer "$@"
' voyager "$@"
