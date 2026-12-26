#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --z-image-diffusers-gguf -m tianyi.platforms.MLU_590.jayn7_z_image_turbo_q4_k_s.infer "$@"
