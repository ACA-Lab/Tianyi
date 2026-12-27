#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/hy-motion:/opt/sdxs
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.hy_motion_1_0.infer "$@"
