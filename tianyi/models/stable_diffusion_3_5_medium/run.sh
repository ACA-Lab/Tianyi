#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/stable_diffusion_3_5_medium/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039 python3 -m tianyi.models.stable_diffusion_3_5_medium.infer "$@"
