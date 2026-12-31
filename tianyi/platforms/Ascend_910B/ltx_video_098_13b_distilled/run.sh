#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/comfy-ltx098:/opt/tianyi/comfy-ltx098/deps:/opt/sd1:/opt/kleinkv:/opt/comfy-qwen:/opt/comfy:/opt/wan
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.ltx_video_098_13b_distilled.infer "$@"
