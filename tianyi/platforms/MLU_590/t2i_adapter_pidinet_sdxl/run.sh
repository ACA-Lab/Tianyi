#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --controlnet-pidinet -m tianyi.platforms.MLU_590.t2i_adapter_pidinet_sdxl.infer "$@"
