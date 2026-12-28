#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/live2diff:/opt/tianyi/live2diff/deps:/opt/wan

if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" -m evaluation.live2diff_edge.score \
        --model live2diff --output-dir /outputs/live2diff/edge "$@"
fi

exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.live2diff.infer "$@"
