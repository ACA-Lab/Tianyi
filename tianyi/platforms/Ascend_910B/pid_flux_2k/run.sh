#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/pid
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.pid_flux_2k.infer "$@"
