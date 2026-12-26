#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-quantstack -m tianyi.platforms.MLU_590.wan22_t2v_a14b_q4_k_m.infer "$@"
