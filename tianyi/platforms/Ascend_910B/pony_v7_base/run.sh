#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/comfy018:/opt/comfy:/opt/sd1:/opt/wan:/opt/flux
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.pony_v7_base.infer "$@"
