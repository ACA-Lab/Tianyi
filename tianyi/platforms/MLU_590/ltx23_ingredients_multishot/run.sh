#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-ingredients -m tianyi.platforms.MLU_590.ltx23_ingredients_multishot.infer "$@"
