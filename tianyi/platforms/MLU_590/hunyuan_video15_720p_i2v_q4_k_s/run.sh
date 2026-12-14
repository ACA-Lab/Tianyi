#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx -m tianyi.platforms.MLU_590.hunyuan_video15_720p_i2v_q4_k_s.infer "$@"
