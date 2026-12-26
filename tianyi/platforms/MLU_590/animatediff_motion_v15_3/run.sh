#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --animatediff-motion -m tianyi.platforms.MLU_590.animatediff_motion_v15_3.infer "$@"
