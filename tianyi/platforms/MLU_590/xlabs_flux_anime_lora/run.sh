#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --xflux-lora -m tianyi.platforms.MLU_590.xlabs_flux_anime_lora.infer "$@"
