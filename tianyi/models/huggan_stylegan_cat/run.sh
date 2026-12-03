#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir outputs/huggan_stylegan_cat
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 env PYTHONPATH=/opt/tianyi/genforce python3 -m tianyi.models.huggan_stylegan_cat.infer "$@"
