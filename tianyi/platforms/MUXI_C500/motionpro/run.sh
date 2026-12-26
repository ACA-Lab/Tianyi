#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
source=/opt/tianyi/motionpro
export TIANYI_MUXI_PYTHONPATH="$source:$source/deps:$source/tools/co-tracker:/opt/tianyi/vbench-runtime/lib/python3.10/site-packages"
if [ "${1:-}" = -m ]; then
    exec "$root/scripts/run_muxic500.sh" "$@"
fi
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.motionpro.infer "$@"
