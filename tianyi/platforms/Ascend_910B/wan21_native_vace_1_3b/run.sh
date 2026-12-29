#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/wan21-vace:/opt/tianyi/vace-preview:/opt/wan:/opt/sd1
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.wan21_native_vace_1_3b.infer "$@"
