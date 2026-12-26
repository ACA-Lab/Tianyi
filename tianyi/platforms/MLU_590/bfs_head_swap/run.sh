#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --comfy-flux2-edit-native -m tianyi.platforms.MLU_590.bfs_head_swap.infer "$@"
