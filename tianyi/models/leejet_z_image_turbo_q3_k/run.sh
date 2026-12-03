#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/leejet_z_image_turbo_q3_k/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf python3 -m tianyi.models.leejet_z_image_turbo_q3_k.infer "$@"
