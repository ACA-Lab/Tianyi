#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/nucleus_image/bench.png
fi
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/kontext041:/opt/peft019:/opt/sdxs
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.nucleus_image.infer "$@"
