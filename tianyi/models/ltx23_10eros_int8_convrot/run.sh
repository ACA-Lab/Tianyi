#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-int8-fast python -m tianyi.models.ltx23_10eros_int8_convrot.infer "$@"
