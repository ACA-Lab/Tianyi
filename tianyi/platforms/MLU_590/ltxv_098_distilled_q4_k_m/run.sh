#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-gguf -m tianyi.platforms.MLU_590.ltxv_098_distilled_q4_k_m.infer "$@"
