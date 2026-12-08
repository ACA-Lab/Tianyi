#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export PYTORCH_ENABLE_SAME_RAND_A100=1
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/dreamcube:/opt/tianyi/dreamcube/deps:/opt/tianyi/diffusers-0.37
exec "$root/scripts/run_muxic500.sh" --bash -c \
    'OPENCV_IO_ENABLE_OPENEXR=1 exec /usr/bin/python3 -B -m tianyi.platforms.MUXI_C500.dreamcube.infer "$@"' \
    dreamcube "$@"
