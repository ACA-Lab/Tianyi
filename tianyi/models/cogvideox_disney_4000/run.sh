#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a person swimming in ocean' --seed 42 --output /outputs/cogvideox_disney_4000/sample.mp4
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 env PYTHONPATH=/opt/tianyi/transformers-4.56 python -m tianyi.models.cogvideox_disney_4000.infer "$@"
