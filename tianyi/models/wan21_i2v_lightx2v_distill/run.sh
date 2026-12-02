#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-lightx2v python -m tianyi.models.wan21_i2v_lightx2v_distill.infer "$@"
