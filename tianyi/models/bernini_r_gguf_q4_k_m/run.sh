#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-bernini-r python -m tianyi.models.bernini_r_gguf_q4_k_m.infer "$@"
