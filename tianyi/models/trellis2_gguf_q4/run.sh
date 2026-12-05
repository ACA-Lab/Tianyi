#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-trellis-cpp python -m tianyi.models.trellis2_gguf_q4.infer "$@"
