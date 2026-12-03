#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-animatelcm python -m tianyi.models.animatelcm_i2v.infer "$@"
