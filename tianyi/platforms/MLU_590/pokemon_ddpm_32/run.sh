#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/pokemon_ddpm_32
fi
exec "$root/scripts/run_mlu590.sh" --ddpm -m tianyi.platforms.MLU_590.pokemon_ddpm_32.infer "$@"
