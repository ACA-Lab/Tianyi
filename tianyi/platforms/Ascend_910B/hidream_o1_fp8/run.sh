#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/hidream-o1-fp8
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.hidream_o1_fp8.infer "$@"
