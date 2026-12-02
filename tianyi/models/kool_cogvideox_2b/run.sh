#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-cogvideox039 python -m tianyi.models.kool_cogvideox_2b.infer "$@"
