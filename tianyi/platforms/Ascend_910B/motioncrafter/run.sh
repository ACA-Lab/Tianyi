#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/motioncrafter:/opt/comfy-qwen:/opt/sd1:/opt/sd15:/opt/flux
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.motioncrafter.infer "$@"
