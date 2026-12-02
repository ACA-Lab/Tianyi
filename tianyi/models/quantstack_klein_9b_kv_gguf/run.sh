#!/usr/bin/env bash
set -eu
root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-ltx-edit-plugins python -m tianyi.models.quantstack_klein_9b_kv_gguf.infer "$@"
