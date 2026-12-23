#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --direct3d-s2 -m tianyi.platforms.MLU_590.direct3d_s2.infer "$@"
