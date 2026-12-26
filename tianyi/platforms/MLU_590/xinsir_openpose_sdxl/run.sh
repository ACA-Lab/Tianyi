#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sdxl-controlnet -m tianyi.platforms.MLU_590.xinsir_openpose_sdxl.infer "$@"
