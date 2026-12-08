#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-py310 \
    bash /workspace/tianyi/models/sit_xl_internal_guidance/author_source.sh \
    python3 -m tianyi.models.sit_xl_internal_guidance.infer "$@"
