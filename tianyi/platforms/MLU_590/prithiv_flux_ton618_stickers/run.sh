#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flux-layout -m tianyi.platforms.MLU_590.prithiv_flux_ton618_stickers.infer "$@"
