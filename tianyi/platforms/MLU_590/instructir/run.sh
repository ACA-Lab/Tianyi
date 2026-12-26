#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --instructir -m tianyi.platforms.MLU_590.instructir.infer "$@"
