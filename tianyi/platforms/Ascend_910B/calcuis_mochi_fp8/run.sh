#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/ComfyUI:/opt/comfy:/opt/wan:/opt/sd15
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.calcuis_mochi_fp8.infer "$@"
