#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/motionpro:/opt/tianyi/motionpro/deps:/opt/tianyi/motionpro/tools/co-tracker:/opt/tianyi/hi3d/deps:/opt/sd15:/opt/vbench
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.motionpro.infer "$@"
