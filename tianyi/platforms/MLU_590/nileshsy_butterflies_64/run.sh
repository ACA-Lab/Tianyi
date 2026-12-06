#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ddpm -m tianyi.platforms.MLU_590.nileshsy_butterflies_64.infer "$@"
