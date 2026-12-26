#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/vec2face
fi
exec "$root/scripts/run_mlu590.sh" --vec2face -m tianyi.platforms.MLU_590.vec2face.infer "$@"
