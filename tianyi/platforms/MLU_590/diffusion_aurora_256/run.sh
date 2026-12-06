#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/diffusion_aurora_256
fi
exec "$root/scripts/run_mlu590.sh" --ddpm-native -m tianyi.platforms.MLU_590.diffusion_aurora_256.infer "$@"
