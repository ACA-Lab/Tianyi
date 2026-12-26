#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/jit_h_32
fi
exec "$root/scripts/run_mlu590.sh" --video-036 -m tianyi.platforms.MLU_590.jit_h_32.infer "$@"
