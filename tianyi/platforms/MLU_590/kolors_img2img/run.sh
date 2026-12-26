#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --kolors-img2img -m tianyi.platforms.MLU_590.kolors_img2img.infer "$@"
