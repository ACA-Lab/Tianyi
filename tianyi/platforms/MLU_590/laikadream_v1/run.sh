#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/laikadream_v1
fi
exec "$root/scripts/run_mlu590.sh" --laikadream -m tianyi.platforms.MLU_590.laikadream_v1.infer "$@"
