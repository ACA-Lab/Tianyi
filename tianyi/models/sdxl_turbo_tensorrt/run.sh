#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-sdxl-turbo-tensorrt python3 -m tianyi.models.sdxl_turbo_tensorrt.infer "$@"
