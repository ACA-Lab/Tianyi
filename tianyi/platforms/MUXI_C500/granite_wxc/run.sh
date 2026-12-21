#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/granite-wxc:/opt/tianyi/granite-wxc/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.granite_wxc.infer "$@"
