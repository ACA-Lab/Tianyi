#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --siglip2-advanced-vision -m tianyi.platforms.MLU_590.siglip2_advanced_vision.infer "$@"
