#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sd1:/opt/sd15:/opt/pixart:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.ltxv_spatial_upscaler.infer "$@"
