#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-skyreels-v1-i2v python -m tianyi.models.skyreels_v1_hunyuan_i2v.infer "$@"
