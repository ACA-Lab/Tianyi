#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-native-gguf-full-load -m tianyi.platforms.MLU_590.city96_qwen_image_q4_k_m.infer "$@"
