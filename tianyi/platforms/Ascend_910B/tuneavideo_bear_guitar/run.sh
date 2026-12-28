#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/tuneavideo:/opt/tianyi/musev/deps
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.tuneavideo_bear_guitar.infer "$@"
