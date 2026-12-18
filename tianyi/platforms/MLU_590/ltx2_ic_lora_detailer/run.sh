#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-detailer -m tianyi.platforms.MLU_590.ltx2_ic_lora_detailer.infer "$@"
