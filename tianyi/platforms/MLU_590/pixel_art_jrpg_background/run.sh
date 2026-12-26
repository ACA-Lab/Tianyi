#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/pixel_art_jrpg_background
fi
exec "$root/scripts/run_mlu590.sh" --ddpm -m tianyi.platforms.MLU_590.pixel_art_jrpg_background.infer "$@"
