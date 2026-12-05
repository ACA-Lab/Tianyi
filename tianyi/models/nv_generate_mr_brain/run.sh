#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-nv-generate python -m tianyi.models.nv_generate_mr_brain.infer "$@"
