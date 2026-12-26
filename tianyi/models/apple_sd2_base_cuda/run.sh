#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-torch26-diffusers036 python -m tianyi.models.apple_sd2_base_cuda.infer "$@"
