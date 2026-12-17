#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --waifu-jit \
    /workspace/tianyi/models/ruwwww_waifu_diffusion/author_source.sh "$@"
