#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --t2i-adapter-canny-sdxl -m tianyi.platforms.MLU_590.t2i_adapter_canny_sdxl.infer "$@"
