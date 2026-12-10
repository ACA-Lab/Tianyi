#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-beyond-reality-z -m tianyi.platforms.MLU_590.beyond_reality_z_image.infer "$@"
