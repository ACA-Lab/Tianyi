#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/void:/opt/klein039:/opt/tianyi/wam:/opt/comfy:/opt/flux

if [[ ${1:-} == --evaluate ]]; then
    shift
    exec bash "$root/scripts/run_ascend910b.sh" --bash -c \
        'PATH="/opt/tianyi/void/bin:$PATH" TORCH_DEVICE_BACKEND_AUTOLOAD=0 exec python -m evaluation.void_lime.evaluate score "$@"' bash "$@"
fi

exec bash "$root/scripts/run_ascend910b.sh" --bash -c \
    'PATH="/opt/tianyi/void/bin:$PATH" exec python -m tianyi.platforms.Ascend_910B.void_video_edit.infer "$@"' bash "$@"
