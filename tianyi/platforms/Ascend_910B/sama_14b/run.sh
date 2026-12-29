#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/sama:/opt/peft017:/opt/comfy:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.sama_14b.infer "$@"
