#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/diffree:/opt/tianyi/diffree/stable_diffusion:/opt/tianyi/k-diffusion:/opt/wan:/opt/tianyi/ultrashape:/opt/comfy
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.diffree.infer "$@"
