#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --turbowan22 -m tianyi.platforms.MLU_590.turbowan22_a14b_i2v.infer "$@"
