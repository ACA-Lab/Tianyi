#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-frame-export-fp16 -m tianyi.platforms.MLU_590.remade_crash_zoom_in.infer "$@"
