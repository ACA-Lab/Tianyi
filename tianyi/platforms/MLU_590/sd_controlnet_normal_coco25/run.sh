#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd-controlnet-normal -m tianyi.platforms.MLU_590.sd_controlnet_normal_coco25.infer "$@"
