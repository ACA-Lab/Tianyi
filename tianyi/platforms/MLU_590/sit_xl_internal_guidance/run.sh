#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sit-xl-internal-guidance \
    /workspace/tianyi/models/sit_xl_internal_guidance/author_source.sh \
    /usr/local/bin/tianyi-mlu-python -m tianyi.platforms.MLU_590.sit_xl_internal_guidance.infer "$@"
