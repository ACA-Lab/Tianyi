#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2 -m tianyi.platforms.MLU_590.flux2_multi_angles_v2.infer "$@"
