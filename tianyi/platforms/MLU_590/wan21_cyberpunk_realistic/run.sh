#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-gguf-native -m tianyi.platforms.MLU_590.wan21_cyberpunk_realistic.infer "$@"
