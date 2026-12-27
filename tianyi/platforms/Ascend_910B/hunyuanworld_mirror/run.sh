#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/eth3d:/opt/tianyi/worldmirror
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.hunyuanworld_mirror.infer "$@"
