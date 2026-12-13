#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-skyreels-i2v -m tianyi.platforms.MLU_590.skyreels_v2_i2v_540p_q3_k_s.infer "$@"
