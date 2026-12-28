#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sd1:/opt/sd15

if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.coco_person_rgbd.evaluate_ascend910b "$@"
fi

exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.ldm3d_4c.infer "$@"
