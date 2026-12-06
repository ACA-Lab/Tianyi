#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
if [ "$#" -eq 0 ]; then
    set -- --output-dir /outputs/huggan_stylegan_cat
fi
exec "$root/scripts/run_mlu590.sh" --genforce -m tianyi.platforms.MLU_590.huggan_stylegan_cat.infer "$@"
