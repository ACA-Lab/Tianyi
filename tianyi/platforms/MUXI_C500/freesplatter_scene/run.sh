#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/freesplatter:/opt/tianyi/freesplatter/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.freesplatter_scene.infer "$@"
