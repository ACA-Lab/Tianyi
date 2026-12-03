#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf python -m tianyi.models.skyreels_v2_i2v_540p_q3_k_s.infer "$@"
