#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
source=/opt/tianyi/livetalk
export TIANYI_ASCEND_PYTHONPATH="/workspace:$source:$source/OmniAvatar:/opt/sd1:/opt/audio:/opt/wan"
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export LIVETALK_SOURCE=/opt/tianyi/livetalk VIDEOX_ATTENTION_TYPE=SDPA XFORMERS_DISABLED=1 TORCH_COMPILE_DISABLE=1
exec python -m tianyi.platforms.Ascend_910B.livetalk.infer "$@"' bash "$@"
