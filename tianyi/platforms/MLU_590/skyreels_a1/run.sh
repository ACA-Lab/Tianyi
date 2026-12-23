#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --skyreels-a1 -m tianyi.platforms.MLU_590.skyreels_a1.infer "$@"
