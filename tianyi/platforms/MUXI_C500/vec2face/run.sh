#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/vec2face
fi
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/vec2face:/opt/tianyi/wam
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.vec2face.infer "$@"
