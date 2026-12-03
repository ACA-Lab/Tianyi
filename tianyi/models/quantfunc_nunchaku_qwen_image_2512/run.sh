#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-nunchaku-qwen037 python -m tianyi.models.quantfunc_nunchaku_qwen_image_2512.infer "$@"
