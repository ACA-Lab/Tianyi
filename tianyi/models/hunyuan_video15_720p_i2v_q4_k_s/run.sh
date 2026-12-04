#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf python -m tianyi.models.hunyuan_video15_720p_i2v_q4_k_s.infer "$@"
