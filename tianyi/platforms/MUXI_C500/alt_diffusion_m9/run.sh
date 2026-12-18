#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
export TIANYI_ASSET_DIR=${TIANYI_ASSET_DIR:-"$root/outputs"}
exec "$root/scripts/run_muxic500.sh" -m tianyi.platforms.MUXI_C500.alt_diffusion_m9.infer "$@"
