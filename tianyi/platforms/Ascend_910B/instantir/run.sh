#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/instantir:/opt/tianyi/instantir/deps
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.instantir.infer "$@"
