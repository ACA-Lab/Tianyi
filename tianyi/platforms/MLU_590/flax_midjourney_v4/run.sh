#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flax-midjourney-v4 -m tianyi.platforms.MLU_590.flax_midjourney_v4.infer "$@"
