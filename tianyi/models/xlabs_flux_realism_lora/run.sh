#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-xflux-realism python3 -m tianyi.models.xlabs_flux_realism_lora.infer "$@"
