#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-cogvideox040 python -m tianyi.models.zai_cogvideox_15_5b_i2v.infer "$@"
