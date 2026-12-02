#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir outputs/tenperformer_butterfly_diffusion
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python3 -m tianyi.models.tenperformer_butterfly_diffusion.infer "$@"
