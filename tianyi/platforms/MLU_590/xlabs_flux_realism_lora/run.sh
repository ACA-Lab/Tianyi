#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --xflux-realism -m tianyi.platforms.MLU_590.xlabs_flux_realism_lora.infer "$@"
