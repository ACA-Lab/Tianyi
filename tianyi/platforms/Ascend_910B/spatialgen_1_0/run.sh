#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/spatialgen:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.spatialgen_1_0.infer "$@"
