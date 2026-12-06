#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-gguf-fused -m tianyi.platforms.MLU_590.wan21_i2v_480p_q4_k_m.infer "$@"
