#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --humo -m tianyi.platforms.MLU_590.humo_1_7b.infer "$@"
