#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --z-image-fp8 -m tianyi.platforms.MLU_590.drbaph_z_image_turbo_fp8.infer "$@"
