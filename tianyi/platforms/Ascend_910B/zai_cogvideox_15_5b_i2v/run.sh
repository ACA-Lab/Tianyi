#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/cogvideox040
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.zai_cogvideox_15_5b_i2v.infer "$@"
