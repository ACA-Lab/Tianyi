#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
source_dir=/opt/tianyi/isotropic3d
export MCDNN_USE_DETERMINISTIC_ALGO=1
export TIANYI_MUXI_IMAGE=${TIANYI_ISOTROPIC3D_IMAGE:-tianyi:isotropic3d-muxic500}
export TIANYI_MUXI_PYTHONPATH="/opt/tianyi/isotropic-deps:/workspace:/opt/isotropic3d-runtime:$source_dir:$source_dir/isotropic"
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.isotropic3d.infer "$@"
