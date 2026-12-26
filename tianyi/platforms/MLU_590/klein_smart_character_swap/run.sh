#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux2 -m tianyi.platforms.MLU_590.klein_smart_character_swap.infer "$@"
