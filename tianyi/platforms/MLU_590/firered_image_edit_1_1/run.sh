#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --firered-image-edit-1-1 -m tianyi.platforms.MLU_590.firered_image_edit_1_1.infer "$@"
