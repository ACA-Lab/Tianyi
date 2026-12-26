#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/da3:/opt/tianyi/da3/src
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.da3_nested_giant_large.infer "$@"
