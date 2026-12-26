#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-kolors-inpaint python -m tianyi.models.kolors_ip_adapter_plus_author.infer "$@"
