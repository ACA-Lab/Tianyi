#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/spatialedit:/opt/sd1:/opt/peft017
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.spatialedit_16b.infer "$@"
