#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/flashtalk:/opt/tianyi/flashtalk/deps:/opt/tianyi/ltx23:/opt/tianyi/humo/deps
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export FLASHTALK_SOURCE=/opt/tianyi/flashtalk
    export PATH="/opt/tianyi/ffmpeg42/bin:$PATH"
    export IMAGEIO_FFMPEG_EXE=/opt/tianyi/ltx23/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2
    exec python3 -B -m tianyi.platforms.MUXI_C500.soulx_flashtalk.infer "$@"
' soulx_flashtalk "$@"
