#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan21-origami -m tianyi.platforms.MLU_590.wan_origami_lora.infer "$@"
