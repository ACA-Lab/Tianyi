#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan-motion-helper -m tianyi.platforms.MLU_590.wan_13b_motion_helper.infer "$@"
