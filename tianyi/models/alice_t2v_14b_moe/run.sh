#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers038 python -m tianyi.models.alice_t2v_14b_moe.infer "$@"
