#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --3dtopia -m tianyi.platforms.MLU_590.threedtopia.infer "$@"
