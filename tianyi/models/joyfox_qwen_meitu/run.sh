#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-layerstyle python -m tianyi.models.joyfox_qwen_meitu.infer "$@"
