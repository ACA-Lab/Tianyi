#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sam-segmentation -m tianyi.platforms.MLU_590.sam_segmentation_controlnet.infer "$@"
