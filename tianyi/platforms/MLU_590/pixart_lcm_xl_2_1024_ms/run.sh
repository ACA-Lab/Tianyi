#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pixart-sigma-900m -m tianyi.platforms.MLU_590.pixart_lcm_xl_2_1024_ms.infer "$@"
