#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/flax:/opt/tianyi/dalle:/opt/sd1
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.flax_midjourney_v4.infer "$@"
