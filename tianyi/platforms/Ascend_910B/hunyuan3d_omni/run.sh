#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/hunyuan3d-omni:/opt/tianyi/ultrashape:/opt/sd1
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.hunyuan3d_omni.infer "$@"
