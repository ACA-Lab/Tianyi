#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --yoso-delight -m tianyi.platforms.MLU_590.yoso_delight.infer "$@"
