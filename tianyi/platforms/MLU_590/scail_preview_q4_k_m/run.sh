#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-scail-preview -m tianyi.platforms.MLU_590.scail_preview_q4_k_m.infer "$@"
