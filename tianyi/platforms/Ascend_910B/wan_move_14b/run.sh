#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/wan-move:/opt/sd1:/opt/wan:/opt/klein039:/opt/comfy
if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.movebench_psnr.evaluate_ascend910b "$@"
fi
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.wan_move_14b.infer "$@"
