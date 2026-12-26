#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-magic-wan-image -m tianyi.platforms.MLU_590.magic_wan_image_v2.infer "$@"
