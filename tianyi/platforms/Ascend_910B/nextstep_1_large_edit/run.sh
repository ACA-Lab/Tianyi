#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/nextstep
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.nextstep_1_large_edit.infer "$@"
