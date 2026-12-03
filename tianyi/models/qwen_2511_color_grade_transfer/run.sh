#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039-tr456 python -m tianyi.models.qwen_2511_color_grade_transfer.infer "$@"
