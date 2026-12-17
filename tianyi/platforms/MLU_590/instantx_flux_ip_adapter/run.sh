#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --instantx-flux-ip -m tianyi.platforms.MLU_590.instantx_flux_ip_adapter.infer "$@"
