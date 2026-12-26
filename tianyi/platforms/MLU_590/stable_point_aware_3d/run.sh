#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --spar3d -m tianyi.platforms.MLU_590.stable_point_aware_3d.infer "$@"
