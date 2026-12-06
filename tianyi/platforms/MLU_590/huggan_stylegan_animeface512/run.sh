#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --genforce -m tianyi.platforms.MLU_590.huggan_stylegan_animeface512.infer "$@"
