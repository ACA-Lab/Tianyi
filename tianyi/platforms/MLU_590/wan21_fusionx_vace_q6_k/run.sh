#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-wan-gguf-vace -m tianyi.platforms.MLU_590.wan21_fusionx_vace_q6_k.infer "$@"
