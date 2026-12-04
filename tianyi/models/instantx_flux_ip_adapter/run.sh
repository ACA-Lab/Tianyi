#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-instantx-flux-ip-adapter python -m tianyi.models.instantx_flux_ip_adapter.infer "$@"
