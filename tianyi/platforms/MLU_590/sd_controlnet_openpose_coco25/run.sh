#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --controlnet-openpose -m tianyi.platforms.MLU_590.sd_controlnet_openpose_coco25.infer "$@"
