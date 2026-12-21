#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mova-360p -m tianyi.platforms.MLU_590.mova_360p.infer "$@"
