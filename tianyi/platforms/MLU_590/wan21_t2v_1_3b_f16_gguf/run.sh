#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan21-t2v-gguf -m tianyi.platforms.MLU_590.wan21_t2v_1_3b_f16_gguf.infer "$@"
