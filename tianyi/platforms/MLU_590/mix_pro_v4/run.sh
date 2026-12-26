#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ambientmix -m tianyi.platforms.MLU_590.mix_pro_v4.infer "$@"
