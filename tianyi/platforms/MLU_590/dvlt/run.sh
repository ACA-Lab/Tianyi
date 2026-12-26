#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --dvlt -m tianyi.platforms.MLU_590.dvlt.infer "$@"
