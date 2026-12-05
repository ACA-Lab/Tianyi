#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-control -m tianyi.platforms.MLU_590.ltx097_canny_control.infer "$@"
