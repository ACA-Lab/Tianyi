#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd-controlnet-scribble -m tianyi.platforms.MLU_590.sd_controlnet_scribble_coco25.infer "$@"
