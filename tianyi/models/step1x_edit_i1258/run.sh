#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-step1x-i1258 python -m tianyi.models.step1x_edit_i1258.infer "$@"
