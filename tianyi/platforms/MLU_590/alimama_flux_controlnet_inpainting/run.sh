#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --alimama-flux-inpainting -m tianyi.platforms.MLU_590.alimama_flux_controlnet_inpainting.infer "$@"
