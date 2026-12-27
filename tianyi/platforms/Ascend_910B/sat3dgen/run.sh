#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/sat3dgen:/opt/sdxs:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.sat3dgen.infer "$@"
