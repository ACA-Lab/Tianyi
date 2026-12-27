#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
leffa=/opt/tianyi/leffa
export TIANYI_ASCEND_PYTHONPATH="$leffa:$leffa/pose:$leffa/pose/projects/DensePose:/opt/sd1:/opt/sd15"
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.leffa.infer "$@"
