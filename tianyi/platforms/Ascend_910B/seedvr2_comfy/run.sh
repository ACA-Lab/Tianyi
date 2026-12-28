#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/seedvr2-comfy/deps

if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" --bash -c \
        'PATH="/opt/tianyi/seedvr2-comfy/bin:$PATH" exec python -m evaluation.reds_seedvr_comfy.evaluate "$@"' bash "$@"
fi

exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.seedvr2_comfy.infer "$@"
