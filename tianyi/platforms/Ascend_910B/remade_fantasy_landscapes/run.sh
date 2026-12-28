#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/wan21-wrapper/ComfyUI:/opt/tianyi/wan21-wrapper:/opt/comfy:/opt/wan:/opt/sam:/opt/peft017:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.remade_fantasy_landscapes.infer "$@"
