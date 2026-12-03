#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/calcuis_hidream_i1_full_q4_k_m/bench.png
fi
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-edit-plugins python3 -m tianyi.models.calcuis_hidream_i1_full_q4_k_m.infer "$@"
