#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sdxs-1b -m tianyi.platforms.MLU_590.sdxs_1b.infer "$@"
