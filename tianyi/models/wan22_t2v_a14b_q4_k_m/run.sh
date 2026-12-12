#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-gguf env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONPATH=/workspace:/opt/ComfyUI python -m tianyi.models.wan22_t2v_a14b_q4_k_m.infer "$@"
