#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --vbvr-ltx23 -m tianyi.platforms.MLU_590.vbvr_ltx23.infer "$@"
