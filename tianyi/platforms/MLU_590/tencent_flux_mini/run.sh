#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-mini -m tianyi.platforms.MLU_590.tencent_flux_mini.infer "$@"
