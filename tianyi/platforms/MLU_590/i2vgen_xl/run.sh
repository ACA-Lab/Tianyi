#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --i2vgen-xl -m tianyi.platforms.MLU_590.i2vgen_xl.infer "$@"
