#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hunyuanvideo_tuxemons/sample.mp4
fi
exec "$root/scripts/run_a100.sh" a100-cu124-py310 env PYTHONPATH=/opt/tianyi/flash-attn python -m tianyi.models.hunyuanvideo_tuxemons.infer "$@"
