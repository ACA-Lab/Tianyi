#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd-image-conditioned -m tianyi.platforms.MLU_590.sd_image_conditioned.infer "$@"
