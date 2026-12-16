#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-037 -m tianyi.platforms.MLU_590.illustrious_v110.infer "$@"
