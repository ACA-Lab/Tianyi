#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-mochi-nf4 python -m tianyi.models.fastmochi_nf4.infer "$@"
