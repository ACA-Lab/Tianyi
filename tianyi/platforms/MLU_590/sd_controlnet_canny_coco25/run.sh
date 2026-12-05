#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd-controlnet-canny -m tianyi.platforms.MLU_590.sd_controlnet_canny_coco25.infer "$@"
