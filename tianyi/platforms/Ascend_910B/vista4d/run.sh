#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/vista4d/deps:/opt/tianyi/wam
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.vista4d.infer "$@"
