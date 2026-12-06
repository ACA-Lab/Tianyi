#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-py310 \
    bash /workspace/tianyi/models/hunyuanworld_panorama/author_source.sh \
    python -m tianyi.models.hunyuanworld_panorama.infer "$@"
