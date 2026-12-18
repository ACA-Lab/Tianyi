#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pcm-sdxl -m tianyi.platforms.MLU_590.pcm_sdxl_normalcfg_4step.infer "$@"
