#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/sdxl_lightning_4step_unet/bench.png
fi
exec "$root/scripts/run_mlu590.sh" --diffusers036-no-tf32 -m tianyi.platforms.MLU_590.sdxl_lightning_4step_unet.infer "$@"
