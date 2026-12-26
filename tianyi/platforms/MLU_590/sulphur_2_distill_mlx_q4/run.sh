#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-sulphur-mlx -m tianyi.platforms.MLU_590.sulphur_2_distill_mlx_q4.infer "$@"
