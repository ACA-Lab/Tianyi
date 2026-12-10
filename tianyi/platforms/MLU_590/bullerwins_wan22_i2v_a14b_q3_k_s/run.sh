#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-native-gguf-full-load -m tianyi.platforms.MLU_590.bullerwins_wan22_i2v_a14b_q3_k_s.infer "$@"
