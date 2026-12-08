#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-gguf-native -m tianyi.platforms.MLU_590.ltx_10eros_v1_gguf.infer "$@"
