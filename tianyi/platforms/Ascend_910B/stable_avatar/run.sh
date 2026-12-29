#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/stable-avatar:/opt/audio:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export TORCH_COMPILE_DISABLE=1 XFORMERS_DISABLED=1
exec python -m tianyi.platforms.Ascend_910B.stable_avatar.infer "$@"' bash "$@"
