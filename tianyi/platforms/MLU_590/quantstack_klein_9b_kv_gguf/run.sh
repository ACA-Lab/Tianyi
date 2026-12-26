#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-klein-kv-gguf -m tianyi.platforms.MLU_590.quantstack_klein_9b_kv_gguf.infer "$@"
