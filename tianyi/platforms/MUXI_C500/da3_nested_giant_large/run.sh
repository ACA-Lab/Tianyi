#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/da3:/opt/tianyi/da3/src
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.da3_nested_giant_large.infer "$@"
