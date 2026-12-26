#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-sd15 -m tianyi.platforms.MLU_590.orange_mixs_aom3a1b.infer "$@"
