#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sd1:/opt/sd15:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.japanese_stable_diffusion.infer "$@"
