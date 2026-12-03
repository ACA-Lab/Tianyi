#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-sd35-ipa python -m tianyi.models.instantx_sd35_large_ip_adapter.infer "$@"
