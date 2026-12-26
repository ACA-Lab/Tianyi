#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-sd35-gguf -m tianyi.platforms.MLU_590.chroma_unlocked_v50_q8_0.infer "$@"
