#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_OMP_NUM_THREADS=8
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/flashhead:/opt/tianyi/flashhead/deps
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export FLASHHEAD_SOURCE=/opt/tianyi/flashhead
    export TORCH_COMPILE_DISABLE=1
    export IMAGEIO_FFMPEG_EXE=/usr/bin/ffmpeg
    export PATH="/opt/maca/ffmpeg/bin:$PATH"
    export LD_LIBRARY_PATH="/opt/maca/ffmpeg/lib:/opt/maca/ffmpeg/thirdparty/lib:$LD_LIBRARY_PATH"
    exec python3 -B -m tianyi.platforms.MUXI_C500.soulx_flashhead.infer "$@"
' bash "$@"
