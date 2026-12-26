#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --klein-0371-451 -m tianyi.platforms.MLU_590.z_image_turbo_technically_color.infer "$@"
