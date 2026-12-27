#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/fixer/src:/opt/tianyi/fixer
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.fixer.infer "$@"
