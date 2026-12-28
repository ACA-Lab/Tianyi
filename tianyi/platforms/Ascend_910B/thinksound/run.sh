#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
source=/opt/tianyi/thinksound
export TIANYI_ASCEND_PYTHONPATH="/workspace:$source:$source/deps:/opt/audio"
if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.vggsound_thinksound.evaluate_ascend910b "$@"
fi
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.thinksound.infer "$@"
