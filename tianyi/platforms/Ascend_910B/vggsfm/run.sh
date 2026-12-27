#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/vggsfm:/opt/tianyi/vggsfm/deps:/opt/parquet19:/opt/sd15:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.vggsfm.infer "$@"
