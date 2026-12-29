#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
launcher="$root/scripts/run_ascend910b.sh"
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/seedvr2:/opt/tianyi/seedvr2/deps

if [[ ${1:-} == --evaluate ]]; then
    shift
    export TIANYI_OUTPUT_DIR=${TIANYI_OUTPUT_DIR:-"$root/outputs/seedvr2_7b/reds"}
    for variant in standard sharp; do
        bash "$launcher" -m evaluation.reds_seedvr.generate --variant "$variant" "$@"
    done
    exec bash "$launcher" -m evaluation.reds_seedvr.score "$@"
fi

exec bash "$launcher" -m tianyi.models.seedvr2_7b.infer "$@"
