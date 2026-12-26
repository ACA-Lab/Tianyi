#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sdxl-lora039 -m tianyi.platforms.MLU_590.archfey_anime.infer "$@"
