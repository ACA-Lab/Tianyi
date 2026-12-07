#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/wam:/opt/tianyi/vbench-runtime/lib/python3.10/site-packages
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.watermark_anything.infer "$@"
