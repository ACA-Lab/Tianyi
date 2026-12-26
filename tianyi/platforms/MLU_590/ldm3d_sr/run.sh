#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ldm3d-sr -m tianyi.platforms.MLU_590.ldm3d_sr.infer "$@"
