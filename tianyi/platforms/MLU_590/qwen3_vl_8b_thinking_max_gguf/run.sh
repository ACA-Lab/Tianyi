#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --qwen3-vl-gguf -m tianyi.platforms.MLU_590.qwen3_vl_8b_thinking_max_gguf.infer "$@"
