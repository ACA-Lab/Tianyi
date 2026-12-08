#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --jade-vfusion3d -m tianyi.platforms.MLU_590.jade_vfusion3d.infer "$@"
