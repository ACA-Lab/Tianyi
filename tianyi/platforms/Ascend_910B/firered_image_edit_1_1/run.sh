#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/quanto:/opt/peft017
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.firered_image_edit_1_1.infer "$@"
