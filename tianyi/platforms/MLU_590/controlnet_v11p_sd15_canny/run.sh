#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --controlnet-canny -m tianyi.platforms.MLU_590.controlnet_v11p_sd15_canny.infer "$@"
