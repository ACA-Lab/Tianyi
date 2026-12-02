#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a person swimming in ocean' --seed 42 --output /outputs/phymotion_causal_forcing/sample.mp4
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 env PYTHONPATH=/opt/phymotion:/opt/tianyi/phymotion-env:/opt/tianyi/flash-attn OMP_NUM_THREADS=8 python -m tianyi.models.phymotion_causal_forcing.infer "$@"
