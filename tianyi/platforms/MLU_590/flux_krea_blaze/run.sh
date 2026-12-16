#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-krea-blaze -m tianyi.platforms.MLU_590.flux_krea_blaze.infer "$@"
