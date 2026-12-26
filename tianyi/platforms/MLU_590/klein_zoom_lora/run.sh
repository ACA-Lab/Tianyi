#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --klein-zoom-lora -m tianyi.platforms.MLU_590.klein_zoom_lora.infer "$@"
