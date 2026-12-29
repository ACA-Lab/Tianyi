#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/hunyuan3d1:/opt/sd1:/opt/sam:/opt/tianyi/one2345/deps:/opt/tianyi/wam:/opt/tianyi/spatialgen
if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.gso_hunyuan3d_1.evaluate_ascend910b "$@"
fi
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.hunyuan3d_1.infer "$@"
