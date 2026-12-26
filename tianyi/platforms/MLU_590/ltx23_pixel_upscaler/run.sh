#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ltx-restoration -m tianyi.platforms.MLU_590.ltx23_pixel_upscaler.infer "$@"
