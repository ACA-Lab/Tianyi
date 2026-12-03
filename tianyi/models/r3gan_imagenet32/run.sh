#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/r3gan_imagenet32
fi
exec "$root/scripts/run_a100.sh" a100-cu124-r3gan python -m tianyi.models.r3gan_imagenet32.infer "$@"
