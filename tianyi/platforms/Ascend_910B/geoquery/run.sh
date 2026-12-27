#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
geo=/opt/tianyi/geoquery
export TIANYI_ASCEND_PYTHONPATH="$geo/train:$geo/src:$geo:$geo/python:/opt/tianyi/wam:/workspace"
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.models.geoquery.infer "$@"
