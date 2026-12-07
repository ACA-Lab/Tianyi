#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --imgedit-stock-451 -m tianyi.platforms.MLU_590.eimis_anime_diffusion_img2img.infer "$@"
