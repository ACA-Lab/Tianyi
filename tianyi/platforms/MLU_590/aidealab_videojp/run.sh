#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --videojp -m tianyi.platforms.MLU_590.aidealab_videojp.infer "$@"
