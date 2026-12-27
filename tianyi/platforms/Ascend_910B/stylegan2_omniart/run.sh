#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/stylegan3
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.stylegan2_omniart.infer "$@"
