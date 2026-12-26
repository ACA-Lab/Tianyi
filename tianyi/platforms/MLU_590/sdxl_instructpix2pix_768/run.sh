#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --imgedit-stock-451 -m tianyi.platforms.MLU_590.sdxl_instructpix2pix_768.infer "$@"
