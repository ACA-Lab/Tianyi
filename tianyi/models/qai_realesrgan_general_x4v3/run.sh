#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ort1192 python3 -m tianyi.models.qai_realesrgan_general_x4v3.infer "$@"
