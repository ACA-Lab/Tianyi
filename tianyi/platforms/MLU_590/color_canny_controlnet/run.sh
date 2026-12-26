#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --color-canny -m tianyi.platforms.MLU_590.color_canny_controlnet.infer "$@"
