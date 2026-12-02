#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir outputs/ceyda_butterfly_gan
fi
exec "$root/scripts/run_a100.sh" a100-cu124-huggingnft python3 -m tianyi.models.ceyda_butterfly_gan.infer "$@"
