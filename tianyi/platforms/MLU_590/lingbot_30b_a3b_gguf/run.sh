#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-lingbot-gguf -m tianyi.platforms.MLU_590.lingbot_30b_a3b_gguf.infer "$@"
