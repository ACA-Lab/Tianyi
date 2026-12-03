#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-diffusers038-tr457 python -m tianyi.models.qwen_image_2512_lightning_4step.infer "$@"
