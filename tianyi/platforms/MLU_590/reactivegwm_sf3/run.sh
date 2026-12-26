#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --reactivegwm-sf3 -m tianyi.platforms.MLU_590.reactivegwm_sf3.infer "$@"
