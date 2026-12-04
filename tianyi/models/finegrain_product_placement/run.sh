#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-finegrain-placement     bash /workspace/tianyi/models/finegrain_product_placement/runtime.sh "$@"
