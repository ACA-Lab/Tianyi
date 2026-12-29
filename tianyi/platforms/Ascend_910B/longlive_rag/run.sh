#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/sd1:/opt/wan:/opt/peft017:/opt/insightface:/opt/pixart:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export XFORMERS_DISABLED=1 TORCH_COMPILE_DISABLE=1
exec python -m tianyi.models.longlive_rag.infer "$@"' bash "$@"
