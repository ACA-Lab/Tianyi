#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/vidtome:/opt/sd1:/opt/wan:/opt/flux

if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" --bash -c \
        'PATH="/opt/ffmpeg44/bin:$PATH" exec python -m evaluation.davis_vidtome.score_ascend910b "$@"' \
        bash --model vidtome --output-dir /outputs/vidtome/davis "$@"
fi

exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.vidtome.infer "$@"
