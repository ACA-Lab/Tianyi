#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/sdxs:/opt/klein039:/opt/pixart
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.prx_1024_t2i_beta.infer "$@"
