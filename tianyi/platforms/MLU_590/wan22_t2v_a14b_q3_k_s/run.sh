#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-gguf-chunked -m tianyi.platforms.MLU_590.wan22_t2v_a14b_q3_k_s.infer "$@"
