#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/mv-dust3r:/opt/tianyi/da3
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.mv_dust3r.infer "$@"
