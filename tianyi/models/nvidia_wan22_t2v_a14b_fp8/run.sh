#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-kontext041 /opt/sdxs/bin/python -m tianyi.models.nvidia_wan22_t2v_a14b_fp8.infer "$@"
