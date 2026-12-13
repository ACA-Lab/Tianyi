#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-sd15 -m tianyi.platforms.MLU_590.realistic_vision_v1_3_karras.infer "$@"
