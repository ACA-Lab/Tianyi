#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --klein-schematic-depth -m tianyi.platforms.MLU_590.klein_schematic_depth.infer "$@"
