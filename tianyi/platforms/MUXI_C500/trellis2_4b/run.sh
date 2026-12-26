#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_MUXI_PYTHONPATH=/opt/tianyi/trellis2:/opt/tianyi/trellis2/o-voxel:/opt/tianyi/trellis2/deps
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.trellis2_4b.infer "$@"
