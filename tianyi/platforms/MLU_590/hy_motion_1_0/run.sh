#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hy-motion -m tianyi.platforms.MLU_590.hy_motion_1_0.infer "$@"
