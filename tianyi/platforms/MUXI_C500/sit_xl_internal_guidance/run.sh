#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/diffusers-0.35:/opt/tianyi/wam:/opt/tianyi/qwen-edit-sdpa
unset PYTORCH_ENABLE_SAME_RAND_A100
exec "$root/scripts/run_muxic500.sh" --bash /workspace/tianyi/models/sit_xl_internal_guidance/author_source.sh \
    python3 -B -m tianyi.platforms.MUXI_C500.sit_xl_internal_guidance.infer "$@"
