#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir outputs/ddpo_aesthetic_celebahq
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python3 -m tianyi.models.ddpo_aesthetic_celebahq.infer "$@"
