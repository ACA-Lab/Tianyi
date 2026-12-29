#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/ultrashape:/opt/sd1:/opt/tianyi/lightningdit
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.hy3d_bench_2048.infer "$@"
