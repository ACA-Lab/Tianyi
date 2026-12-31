#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/boogu_image_01_base/bench.png
fi
export TIANYI_ASCEND_PYTHONPATH=/opt/tianyi/boogu:/opt/sd1:/opt/flux
exec bash "$root/scripts/run_ascend910b.sh" -m tianyi.platforms.Ascend_910B.boogu_image_01_base.infer "$@"
