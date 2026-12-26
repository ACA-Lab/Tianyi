#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" -m tianyi.platforms.MLU_590.juggernaut_xl_v9.infer "$@"
