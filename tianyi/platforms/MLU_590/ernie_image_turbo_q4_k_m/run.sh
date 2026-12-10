#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-z-image-gguf-full-load -m tianyi.platforms.MLU_590.ernie_image_turbo_q4_k_m.infer "$@"
