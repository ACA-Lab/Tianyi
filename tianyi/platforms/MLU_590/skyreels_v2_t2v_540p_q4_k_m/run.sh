#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-skyreels-t2v -m tianyi.platforms.MLU_590.skyreels_v2_t2v_540p_q4_k_m.infer "$@"
