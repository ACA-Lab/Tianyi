#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/triposr
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.triposr_ios.infer "$@"
