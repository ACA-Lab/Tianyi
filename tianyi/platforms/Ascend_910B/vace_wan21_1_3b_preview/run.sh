#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/vace-preview:/opt/wan:/opt/sd1
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.vace_wan21_1_3b_preview.infer "$@"
