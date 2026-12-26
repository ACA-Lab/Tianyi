#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ecomid -m tianyi.platforms.MLU_590.ecomid_sdxl.infer "$@"
