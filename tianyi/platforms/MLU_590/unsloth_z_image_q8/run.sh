#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-z-image-gguf-full-load -m tianyi.platforms.MLU_590.unsloth_z_image_q8.infer "$@"
