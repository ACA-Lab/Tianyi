#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx -m tianyi.platforms.MLU_590.flux_krea_extracted_rank256.infer "$@"
