#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/idm-vton:/opt/wan:/opt/klein039:/opt/comfy-qwen
exec bash "$root/scripts/run_ascend910b.sh" --bash /workspace/tianyi/models/idm_vton/runtime.sh \
    tianyi.platforms.Ascend_910B.idm_vton.infer "$@"
