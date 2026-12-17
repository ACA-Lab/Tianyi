#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ctm -m tianyi.platforms.MLU_590.ctm_lsun_bedroom.infer "$@"
