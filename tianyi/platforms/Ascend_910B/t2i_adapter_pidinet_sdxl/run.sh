#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/pidinet:/opt/sd1:/opt/wan:/opt/klein:/opt/comfy-qwen:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.t2i_adapter_pidinet_sdxl.infer "$@"
