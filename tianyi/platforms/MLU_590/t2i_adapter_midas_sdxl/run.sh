#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --midas-adapter -m tianyi.platforms.MLU_590.t2i_adapter_midas_sdxl.infer "$@"
