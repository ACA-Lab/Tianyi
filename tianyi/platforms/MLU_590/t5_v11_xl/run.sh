#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --t5-span-nll -m tianyi.platforms.MLU_590.t5_v11_xl.infer "$@"
