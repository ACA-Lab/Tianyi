#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/flux:/opt/sd1:/opt/sd15:/opt/tianyi/nunchaku-z:/opt/tianyi/nunchaku
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.nunchaku_z_image_turbo.infer "$@"
