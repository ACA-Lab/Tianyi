#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/replicant_v1_0/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 \
    env PYTHONPATH=/opt/tianyi/k-diffusion python3 -m tianyi.models.replicant_v1_0.infer "$@"
