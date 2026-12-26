#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --trellis-image-large -m tianyi.platforms.MLU_590.trellis_image_large.infer "$@"
