#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --joyhallo -m tianyi.platforms.MLU_590.joyhallo_v1.infer "$@"
