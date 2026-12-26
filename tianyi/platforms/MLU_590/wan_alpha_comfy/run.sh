#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-alpha -m tianyi.platforms.MLU_590.wan_alpha_comfy.infer "$@"
