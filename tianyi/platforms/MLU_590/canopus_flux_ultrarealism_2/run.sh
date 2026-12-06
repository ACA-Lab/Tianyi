#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" -m tianyi.platforms.MLU_590.canopus_flux_ultrarealism_2.infer "$@"
