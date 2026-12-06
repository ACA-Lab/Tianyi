#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-cosmos3 python -m tianyi.models.cosmos3_super_t2i.infer "$@"
