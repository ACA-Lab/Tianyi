#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/joyvasa:/opt/audio:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" --bash env XFORMERS_DISABLED=1 TORCH_COMPILE_DISABLE=1 python -m tianyi.platforms.Ascend_910B.joyvasa.infer "$@"
