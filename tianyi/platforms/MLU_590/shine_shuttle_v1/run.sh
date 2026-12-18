#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --shine-shuttle -m tianyi.platforms.MLU_590.shine_shuttle_v1.infer "$@"
