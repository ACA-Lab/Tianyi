#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/diffbir-v1:/opt/lightning19
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.diffbir_v1_general.infer "$@"
