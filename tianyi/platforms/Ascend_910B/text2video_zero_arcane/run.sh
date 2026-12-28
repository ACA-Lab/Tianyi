#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sd1:/opt/sd15:/opt/tianyi/imm
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.text2video_zero_arcane.infer "$@"
