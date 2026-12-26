#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-ltx-int4 -m tianyi.platforms.MLU_590.ltx23_mlx_q4_cuda.infer "$@"
