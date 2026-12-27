#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
TIANYI_ASCEND_PYTHONPATH=/opt/cpu26:/opt/comfy-qwen:/opt/wan:/opt/sd15 bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.rmbg2 "$@"
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/kolors:/opt/sd1:/opt/wan:/opt/klein039
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.kolors_inpainting.infer "$@"
