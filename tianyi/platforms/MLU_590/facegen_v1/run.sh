#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/facegen_v1
fi
exec "$root/scripts/run_mlu590.sh" --facegen-v1 -m tianyi.platforms.MLU_590.facegen_v1.infer "$@"
