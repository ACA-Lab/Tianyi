#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mar-base \
    /workspace/tianyi/models/mar_base/author_source.sh --mlu590 \
    /usr/local/bin/tianyi-mlu-python -m tianyi.platforms.MLU_590.mar_base.infer "$@"
