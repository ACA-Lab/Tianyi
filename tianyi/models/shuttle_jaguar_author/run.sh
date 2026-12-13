#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/shuttle_jaguar_author/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python3 -m tianyi.models.shuttle_jaguar_author.infer "$@"
