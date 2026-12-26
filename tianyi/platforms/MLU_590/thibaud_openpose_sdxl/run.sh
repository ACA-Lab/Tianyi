#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sdxl-controlnet-euler -m tianyi.platforms.MLU_590.thibaud_openpose_sdxl.infer "$@"
