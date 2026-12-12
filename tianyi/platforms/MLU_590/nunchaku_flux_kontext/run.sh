#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --nunchaku-flux-fill -m tianyi.platforms.MLU_590.nunchaku_flux_kontext.infer "$@"
