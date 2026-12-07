#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --zero123 -m tianyi.platforms.MLU_590.stable_zero123.infer "$@"
