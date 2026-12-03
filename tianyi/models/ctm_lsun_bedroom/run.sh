#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir outputs/ctm_lsun_bedroom
fi
exec "$root/scripts/run_a100.sh" a100-cu124-ctm python3 -m tianyi.models.ctm_lsun_bedroom.infer "$@"
