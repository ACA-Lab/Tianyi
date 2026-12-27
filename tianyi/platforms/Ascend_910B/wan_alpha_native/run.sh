#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/wan-alpha-v1:/opt/wan:/opt/sd1:/opt/pixart:/opt/insightface
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.wan_alpha_native.infer "$@"
