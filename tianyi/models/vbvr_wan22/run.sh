#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-wan-torchao python -m tianyi.models.vbvr_wan22.infer "$@"
