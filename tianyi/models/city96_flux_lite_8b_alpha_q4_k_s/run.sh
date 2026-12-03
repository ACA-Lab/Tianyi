#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/city96_flux_lite_8b_alpha_q4_k_s/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf python3 -m tianyi.models.city96_flux_lite_8b_alpha_q4_k_s.infer "$@"
