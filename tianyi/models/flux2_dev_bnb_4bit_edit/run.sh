#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-flux2-nf4 python3 -m tianyi.models.flux2_dev_bnb_4bit_edit.infer "$@"
