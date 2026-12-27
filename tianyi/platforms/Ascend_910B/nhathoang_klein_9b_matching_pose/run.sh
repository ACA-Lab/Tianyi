#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/klein
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.nhathoang_klein_9b_matching_pose.infer "$@"
