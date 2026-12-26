#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-gguf -m tianyi.platforms.MLU_590.wan21_t2v_1_3b_q4_0.infer "$@"
