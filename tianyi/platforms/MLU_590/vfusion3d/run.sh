#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --vfusion3d -m tianyi.platforms.MLU_590.vfusion3d.infer "$@"
