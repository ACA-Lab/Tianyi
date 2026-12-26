#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hunyuanworld-panorama \
    -m tianyi.platforms.MLU_590.hunyuanworld_panorama.infer "$@"
