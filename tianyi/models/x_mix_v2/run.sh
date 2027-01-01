#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/x_mix_v2/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 \
    env PYTHONPATH=/opt/tianyi/k-diffusion OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
    python3 -m tianyi.models.x_mix_v2.infer "$@"
