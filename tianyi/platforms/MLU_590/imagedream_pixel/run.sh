#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --imagedream-pixel -m tianyi.platforms.MLU_590.imagedream_pixel.infer "$@"
