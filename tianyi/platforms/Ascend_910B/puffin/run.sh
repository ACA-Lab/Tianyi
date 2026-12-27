#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/puffin:/opt/wan:/opt/tianyi/kairos/deps
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.puffin.infer "$@"
