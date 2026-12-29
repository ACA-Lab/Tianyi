#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/bernini-mlx:/opt/tianyi/bernini
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.bernini_r_mlx_int4.infer "$@"
