#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/flux:/opt/sd1:/opt/comfy:/opt/tianyi/spatialedit
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.shuttle_3_diffusion_q8_0.infer "$@"
