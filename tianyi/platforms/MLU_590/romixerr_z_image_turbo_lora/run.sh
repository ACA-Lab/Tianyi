#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --z-image-lora-native -m tianyi.platforms.MLU_590.romixerr_z_image_turbo_lora.infer "$@"
