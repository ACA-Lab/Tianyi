#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sit-redi-xl2 \
    /workspace/tianyi/models/sit_redi_xl2/author_source.sh \
    /usr/local/bin/tianyi-mlu-python -m tianyi.platforms.MLU_590.sit_redi_xl2.infer "$@"
