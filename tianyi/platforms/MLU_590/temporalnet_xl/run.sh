#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --temporalnet-xl -m tianyi.platforms.MLU_590.temporalnet_xl.infer "$@"
