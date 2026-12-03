#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-direct3d-s2 python -m tianyi.models.direct3d_s2.infer "$@"
