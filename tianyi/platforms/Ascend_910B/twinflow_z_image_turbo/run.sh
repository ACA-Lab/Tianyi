#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/twinflow:/opt/tianyi/twinflow/src:/opt/twinflow:/opt/sd1:/opt/wan:/opt/flux
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.twinflow_z_image_turbo.infer "$@"
