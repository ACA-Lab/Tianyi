#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-py310 python -m tianyi.models.realesrgan_general_x4v3_pytorch.infer "$@"
