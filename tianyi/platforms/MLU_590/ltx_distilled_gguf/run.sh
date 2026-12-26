#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-distilled-q6 -m tianyi.platforms.MLU_590.ltx_distilled_gguf.infer "$@"
