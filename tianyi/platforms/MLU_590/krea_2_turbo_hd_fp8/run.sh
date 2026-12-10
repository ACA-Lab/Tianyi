#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-krea-hd -m tianyi.platforms.MLU_590.krea_2_turbo_hd_fp8.infer "$@"
