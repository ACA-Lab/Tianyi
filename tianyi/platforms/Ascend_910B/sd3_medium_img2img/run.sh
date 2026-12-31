#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sd1:/opt/comfy-qwen:/opt/sd15:/opt/peft017:/opt/flux036
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.sd3_medium_img2img.infer "$@"
