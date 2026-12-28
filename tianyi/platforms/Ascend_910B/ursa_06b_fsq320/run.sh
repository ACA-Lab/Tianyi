#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/ursa
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.ursa_06b_fsq320.infer "$@"
