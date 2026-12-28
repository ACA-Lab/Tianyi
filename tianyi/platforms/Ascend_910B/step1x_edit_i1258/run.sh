#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/step1x-i1258:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.step1x_edit_i1258.infer "$@"
