#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --boogu-fp8 -m tianyi.platforms.MLU_590.boogu_image_01_turbo_fp8.infer "$@"
