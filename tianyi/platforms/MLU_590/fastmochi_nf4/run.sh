#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --fastmochi-nf4 -m tianyi.platforms.MLU_590.fastmochi_nf4.infer "$@"
