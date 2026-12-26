#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sdxl-zoe -m tianyi.platforms.MLU_590.diffusers_zoe_depth_sdxl.infer "$@"
