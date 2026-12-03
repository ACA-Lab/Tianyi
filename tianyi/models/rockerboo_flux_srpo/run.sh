#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1,2}
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python3 -m tianyi.models.rockerboo_flux_srpo.infer "$@"
