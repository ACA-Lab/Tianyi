#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/one-to-all/video-generation:/opt/tianyi/one-to-all/deps:/opt/wan:/opt/pixart:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.one_to_all_13b.infer "$@"
