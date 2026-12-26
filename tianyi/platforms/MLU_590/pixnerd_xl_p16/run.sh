#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pixnerd -m tianyi.platforms.MLU_590.pixnerd_xl_p16.infer "$@"
