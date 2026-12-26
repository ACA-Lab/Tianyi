#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/en3d/lib/animation
exec "$root/scripts/run_muxic500.sh" --cpu --bash -c \
    'PATH=/opt/blender-3.1.2:$PATH TMPDIR=/outputs exec python3 -B "$@"' \
    python3 -m tianyi.platforms.MUXI_C500.en3d_animation.infer "$@"
