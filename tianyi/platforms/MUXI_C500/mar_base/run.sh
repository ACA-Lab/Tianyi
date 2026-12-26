#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/wam
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" --bash /workspace/tianyi/models/mar_base/author_source.sh \
    python3 -B -m tianyi.platforms.MUXI_C500.mar_base.infer "$@"
