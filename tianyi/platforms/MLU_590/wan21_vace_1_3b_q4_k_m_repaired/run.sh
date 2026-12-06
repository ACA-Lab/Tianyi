#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-gguf-vace -m tianyi.platforms.MLU_590.wan21_vace_1_3b_q4_k_m_repaired.infer "$@"
