#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-nvfp4 -m tianyi.platforms.MLU_590.ltx23_distilled_nvfp4.infer "$@"
