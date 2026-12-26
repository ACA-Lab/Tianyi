#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a photo of a bench' --output /outputs/wuerstchen/bench.png
fi
exec "$root/scripts/run_mlu590.sh" --diffusers039-transformers457 -m tianyi.platforms.MLU_590.wuerstchen.infer "$@"
