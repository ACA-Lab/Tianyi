#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sd1:/opt/sd15:/opt/peft017
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
exec python -m tianyi.platforms.Ascend_910B.z_image.infer "$@"' bash "$@"
