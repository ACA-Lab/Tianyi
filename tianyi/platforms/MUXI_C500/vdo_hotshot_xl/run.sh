#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/hotshot-xl:/opt/tianyi/vace-preview:/opt/tianyi/av-17.1
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.vdo_hotshot_xl.infer "$@"
