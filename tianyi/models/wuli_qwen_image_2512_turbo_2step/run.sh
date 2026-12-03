#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers039-tr456 python -m tianyi.models.wuli_qwen_image_2512_turbo_2step.infer "$@"
