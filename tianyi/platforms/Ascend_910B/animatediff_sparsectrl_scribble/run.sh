#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/sparsectrl:/opt/sdxl030
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.animatediff_sparsectrl_scribble.infer "$@"
