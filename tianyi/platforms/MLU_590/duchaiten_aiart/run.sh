#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --eimis -m tianyi.platforms.MLU_590.duchaiten_aiart.infer "$@"
