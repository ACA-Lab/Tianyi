#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-nunchaku031 python -m tianyi.models.nunchaku_031_flux1_dev.infer "$@"
