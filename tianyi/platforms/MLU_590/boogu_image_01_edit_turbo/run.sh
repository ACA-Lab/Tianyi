#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --boogu-edit -m tianyi.platforms.MLU_590.boogu_image_01_edit_turbo.infer "$@"
