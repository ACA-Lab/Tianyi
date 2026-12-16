#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd-v1-4-original -m tianyi.platforms.MLU_590.sd_v1_4_original.infer "$@"
