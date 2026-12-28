#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/pixeldit:/opt/tianyi/pixeldit/t2i
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.pixeldit_1300m_1024.infer "$@"
