#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --i1 -m tianyi.platforms.MLU_590.i1_3b.infer "$@"
