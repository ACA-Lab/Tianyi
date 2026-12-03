#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-fastwan-vsa python -m tianyi.models.fastwan21_t2v_1_3b.infer "$@"
