#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --z-image-037 -m tianyi.platforms.MLU_590.z_image_turbo_childrens_drawings.infer "$@"
