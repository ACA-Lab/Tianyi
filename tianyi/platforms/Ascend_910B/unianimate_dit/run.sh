#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/unianimate:/opt/sam:/opt/wan:/opt/sd1:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export TORCH_COMPILE_DISABLE=1 XFORMERS_DISABLED=1 VIDEOX_ATTENTION_TYPE=SDPA PLATFORM=ascend_npu
exec python -m tianyi.platforms.Ascend_910B.unianimate_dit.infer "$@"' bash "$@"
