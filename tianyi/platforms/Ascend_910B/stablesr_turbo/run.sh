#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/stablesr-turbo:/opt/lightning19:/opt/tianyi/wam:/opt/comfy-qwen:/opt/comfy:/opt/pixart:/opt/flux
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.stablesr_turbo.infer "$@"
