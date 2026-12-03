#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-kontext041 /opt/sdxs/bin/python -m tianyi.models.qwen_image_edit_pruning.infer "$@"
