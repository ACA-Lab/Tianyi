#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-native-gguf -m tianyi.platforms.MLU_590.wan21_i2v_720p_q3_k_s.infer "$@"
