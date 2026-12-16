#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/tenperformer_butterfly_diffusion
fi
exec "$root/scripts/run_mlu590.sh" --video-036 -m tianyi.platforms.MLU_590.tenperformer_butterfly_diffusion.infer "$@"
