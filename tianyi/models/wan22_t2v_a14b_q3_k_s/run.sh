#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
export GPU_ID=${GPU_ID:-0,1}
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf-ffmpeg44 python -m tianyi.models.wan22_t2v_a14b_q3_k_s.infer "$@"
