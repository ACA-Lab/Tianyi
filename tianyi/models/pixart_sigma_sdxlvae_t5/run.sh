#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/pixart_sigma_sdxlvae_t5/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-pixart-caption python3 -m tianyi.models.pixart_sigma_sdxlvae_t5.infer "$@"
