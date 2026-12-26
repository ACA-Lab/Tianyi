#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/google_ddpm_bedroom
fi
exec "$root/scripts/run_mlu590.sh" --ddpm-bedroom -m tianyi.platforms.MLU_590.google_ddpm_bedroom.infer "$@"
