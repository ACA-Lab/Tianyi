#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/motionstreamer/src/Evaluator_272:/opt/tianyi/motionstreamer/src:/opt/tianyi/motionstreamer/deps:/opt/sdxl030:/opt/tianyi/wam:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.motionstreamer.infer "$@"
