#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-cosmos-predict2 python3 -m tianyi.models.cosmos_predict2_2b_t2i.infer "$@"
