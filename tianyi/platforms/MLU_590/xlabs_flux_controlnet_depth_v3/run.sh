#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --xflux-controlnet -m tianyi.platforms.MLU_590.xlabs_flux_controlnet_depth_v3.infer "$@"
