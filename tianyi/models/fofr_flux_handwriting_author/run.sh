#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python3 -m tianyi.models.fofr_flux_handwriting_author.infer "$@"
