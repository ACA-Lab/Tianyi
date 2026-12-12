#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-ti2v-gguf -m tianyi.platforms.MLU_590.wan22_ti2v_5b_q6_k.infer "$@"
