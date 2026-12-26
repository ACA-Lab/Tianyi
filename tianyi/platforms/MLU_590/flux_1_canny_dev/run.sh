#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-control-dev -m tianyi.platforms.MLU_590.flux_1_canny_dev.infer "$@"
