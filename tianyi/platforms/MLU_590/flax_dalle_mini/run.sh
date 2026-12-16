#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flax-dalle-mini -m tianyi.platforms.MLU_590.flax_dalle_mini.infer "$@"
