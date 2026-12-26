#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd15-img2img -m tianyi.platforms.MLU_590.sd15_official_img2img.infer "$@"
