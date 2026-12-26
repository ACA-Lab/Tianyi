#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-native-gguf-full-load -m tianyi.platforms.MLU_590.wan22_ti2v_5b_turbo_q3_k_l.infer "$@"
