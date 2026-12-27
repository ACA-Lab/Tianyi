#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/imm:/opt/sd1:/opt/wan
if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.imm_imagenetv2.evaluate_ascend910b "$@"
fi
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.luma_imm.infer "$@"
