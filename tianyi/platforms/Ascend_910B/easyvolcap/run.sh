#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/easyvolcap:/opt/tianyi/easyvolcap/deps
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.easyvolcap.infer "$@"
