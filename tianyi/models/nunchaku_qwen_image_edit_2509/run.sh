#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-nunchaku-qwen036 python3 -m tianyi.models.nunchaku_qwen_image_edit_2509.infer "$@"
