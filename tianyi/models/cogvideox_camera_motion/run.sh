#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039-tr456 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 python -m tianyi.models.cogvideox_camera_motion.infer "$@"
