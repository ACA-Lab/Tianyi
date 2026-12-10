#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sat3dgen -m tianyi.platforms.MLU_590.sat3dgen.infer "$@"
