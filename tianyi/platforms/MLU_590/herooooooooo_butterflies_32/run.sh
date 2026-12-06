#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/herooooooooo_butterflies_32
fi
exec "$root/scripts/run_mlu590.sh" --ddpm-native -m tianyi.platforms.MLU_590.herooooooooo_butterflies_32.infer "$@"
