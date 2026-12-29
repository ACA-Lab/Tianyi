#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/hunyuan3d21/hy3dshape:/opt/sd1:/opt/sd15:/opt/vbench
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.hunyuan3d_21_shape.infer "$@"
