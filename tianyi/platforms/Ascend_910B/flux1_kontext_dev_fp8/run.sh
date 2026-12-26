#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/ComfyUI:/opt/comfy:/opt/kleinkv
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.flux1_kontext_dev_fp8.infer "$@"
