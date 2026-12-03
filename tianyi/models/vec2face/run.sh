#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/vec2face
fi
exec "$root/scripts/run_a100.sh" a100-cu124-vec2face python3 -m tianyi.models.vec2face.infer "$@"
