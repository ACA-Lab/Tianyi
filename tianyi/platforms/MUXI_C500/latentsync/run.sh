#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/latentsync:/opt/tianyi/latentsync/deps:/opt/tianyi/transformers-4.51:/opt/tianyi/vace-preview:/opt/tianyi/gigatime/deps:/opt/tianyi/da3:/opt/tianyi/stream-diffvsr/deps
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" --bash -c '
    export PATH="/opt/maca/ffmpeg/bin:$PATH"
    export LD_LIBRARY_PATH="/opt/maca/ffmpeg/lib:/opt/maca/ffmpeg/thirdparty/lib:$LD_LIBRARY_PATH"
    exec python3 -B -m tianyi.platforms.MUXI_C500.latentsync.infer "$@"
' bash "$@"
