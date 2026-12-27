#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/fastwan:/opt/wan:/opt/sd1
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.fastwan_qad_1_3b_sa2.infer "$@"
