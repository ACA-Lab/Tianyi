#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-cogvideo-sat python -m tianyi.models.cogvideox15_5b_sat.infer "$@"
