#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ideogram4-nf4 python -m tianyi.models.ideogram_4_nf4.infer "$@"
