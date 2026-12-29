#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/lumen:/opt/sd1:/opt/wan:/opt/insightface:/opt/pixart:/opt/peft017
exec bash "$root/scripts/run_ascend910b.sh" --bash -c 'export XFORMERS_DISABLED=1 TORCH_COMPILE_DISABLE=1
exec python -m tianyi.platforms.Ascend_910B.lumen.infer "$@"' bash "$@"
