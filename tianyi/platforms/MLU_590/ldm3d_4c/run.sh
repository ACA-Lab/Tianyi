#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ldm3d -m tianyi.platforms.MLU_590.ldm3d_4c.infer "$@"
