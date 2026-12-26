#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-native-gguf -m tianyi.platforms.MLU_590.city96_flux_lite_8b_alpha_q4_k_s.infer "$@"
