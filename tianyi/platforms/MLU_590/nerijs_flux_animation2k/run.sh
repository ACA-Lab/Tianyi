#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-lora039 -m tianyi.platforms.MLU_590.nerijs_flux_animation2k.infer "$@"
