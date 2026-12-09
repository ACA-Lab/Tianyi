#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --skyreels-v3-a2v -m tianyi.platforms.MLU_590.skyreels_v3_a2v.infer "$@"
