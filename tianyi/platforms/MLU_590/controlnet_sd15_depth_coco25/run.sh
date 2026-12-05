#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --controlnet-depth -m tianyi.platforms.MLU_590.controlnet_sd15_depth_coco25.infer "$@"
