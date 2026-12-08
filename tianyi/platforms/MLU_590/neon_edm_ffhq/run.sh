#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --r3gan -m tianyi.platforms.MLU_590.neon_edm_ffhq.infer "$@"
