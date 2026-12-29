#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/sv3d:/opt/tianyi/sv3d/deps:/opt/watermark:/opt/wan:/opt/tianyi/one2345/deps:/opt/pixart:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export TORCH_COMPILE_DISABLE=1 DISABLE_XFORMERS=1 XFORMERS_DISABLED=1 OMP_NUM_THREADS=4
exec python -m tianyi.platforms.Ascend_910B.sv3d_p.infer "$@"' bash "$@"
