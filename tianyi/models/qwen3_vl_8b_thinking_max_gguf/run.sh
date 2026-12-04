#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
exec "$root/scripts/run_a100.sh" a100-cu124-llama-mtmd python -m tianyi.models.qwen3_vl_8b_thinking_max_gguf.infer "$@"
