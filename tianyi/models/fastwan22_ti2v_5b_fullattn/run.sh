#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-fastwan-full python -m tianyi.models.fastwan22_ti2v_5b_fullattn.infer "$@"
