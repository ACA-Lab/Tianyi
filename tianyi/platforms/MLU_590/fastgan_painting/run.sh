#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/fastgan_painting
fi
exec "$root/scripts/run_mlu590.sh" --fastgan -m tianyi.platforms.MLU_590.fastgan_painting.infer "$@"
