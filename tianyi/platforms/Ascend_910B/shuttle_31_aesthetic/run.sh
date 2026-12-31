#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/flux036
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'OPENBLAS_NUM_THREADS=1 exec python -m tianyi.platforms.Ascend_910B.shuttle_31_aesthetic.infer "$@"' bash "$@"
