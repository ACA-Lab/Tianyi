#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sdxl-base-img2img -m tianyi.platforms.MLU_590.sdxl_refiner_1_img2img.infer "$@"
