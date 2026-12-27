#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASCEND_PYTHONPATH=/opt/eth3d:/opt/tianyi/dvlt/src
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.dvlt.infer "$@"
