#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/raven:/opt/sd1:/opt/wan:/opt/peft017:/opt/insightface:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" --bash -ec 'cd /opt/tianyi/raven
export XFORMERS_DISABLED=1 TORCH_COMPILE_DISABLE=1
exec python -m tianyi.platforms.Ascend_910B.raven.infer "$@"' bash "$@"
