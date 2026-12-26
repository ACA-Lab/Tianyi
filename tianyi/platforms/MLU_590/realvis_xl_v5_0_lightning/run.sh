#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/realvis_xl_v5_0_lightning/bench.png
fi
exec "$root/scripts/run_mlu590.sh" --diffusers036-no-tf32 -m tianyi.platforms.MLU_590.realvis_xl_v5_0_lightning.infer "$@"
