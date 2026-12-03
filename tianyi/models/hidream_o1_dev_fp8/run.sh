#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-hidream-o1-fp8 python -m tianyi.models.hidream_o1_dev_fp8.infer "$@"
