#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-xflux python -m tianyi.models.raulc_flux_openpose.infer "$@"
