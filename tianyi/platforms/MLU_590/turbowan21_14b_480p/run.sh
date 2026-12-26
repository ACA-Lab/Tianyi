#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --turbowan -m tianyi.platforms.MLU_590.turbowan21_14b_480p.infer "$@"
