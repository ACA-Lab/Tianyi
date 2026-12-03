#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers-gguf python -m tianyi.models.wan21_t2v_1_3b_f16_gguf.infer "$@"
