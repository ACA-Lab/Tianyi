#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-native-gguf -m tianyi.platforms.MLU_590.falai_flux2_dev_turbo_q8_0.infer "$@"
