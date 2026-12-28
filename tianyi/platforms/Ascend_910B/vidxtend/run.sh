#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/vidxtend/src:/opt/tianyi/instantir/deps:/opt/vbench
module=tianyi.platforms.Ascend_910B.vidxtend.infer
if [[ ${1:-} == --evaluate ]]; then
    shift
    module=evaluation.msrvtt_vidxtend.evaluate_ascend910b
    set -- --output-dir /outputs/vidxtend --x264-avx2 "$@"
fi
exec bash "$root/scripts/run_ascend910b.sh" -m "$module" "$@"
