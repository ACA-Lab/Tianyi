#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
game=/opt/tianyi/gamecraft
export TIANYI_ASCEND_PYTHONPATH="/workspace:$game:$game/deps"

if [[ ${1:-} == --evaluate ]]; then
    shift
    wbench=/opt/tianyi/wbench
    mega="$wbench/third_party/mega-sam"
    export TIANYI_ASCEND_PYTHONPATH+=":$wbench:$mega/UniDepth:$mega/Depth-Anything:/opt/tianyi/mapanything/dinov2"
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.wbench_navigation.evaluate_ascend910b "$@"
fi

exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.hunyuan_gamecraft.infer "$@"
