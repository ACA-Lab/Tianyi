#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers040-tr581-gguf python -m tianyi.models.motif_video_2b_q5_k_m.infer "$@"
