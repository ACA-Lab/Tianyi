#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-blitz-head-swap -m tianyi.platforms.MLU_590.blitz_head_swap.infer "$@"
