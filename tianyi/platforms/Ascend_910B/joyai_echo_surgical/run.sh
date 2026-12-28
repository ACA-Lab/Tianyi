#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/ComfyUI:/opt/comfy:/opt/tianyi/joyai-echo:/opt/tianyi/joyai-echo/joyecho/libs
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.joyai_echo_surgical.infer "$@"
