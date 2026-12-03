#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-flash-sd3 python -m tianyi.models.flash_sd3.infer "$@"
