#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/workspace:/opt/tianyi/yume-5b:/opt/sd1:/opt/wan:/opt/pixart:/opt/insightface
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.yume_5b_720p.infer "$@"
