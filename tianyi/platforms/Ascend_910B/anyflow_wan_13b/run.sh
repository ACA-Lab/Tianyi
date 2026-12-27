#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/anyflow:/opt/tianyi/anyflow/tr450:/opt/wan:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.anyflow_wan_13b.infer "$@"
