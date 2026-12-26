#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/peft017
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.qwen_image_2512_lightning_4step.infer "$@"
