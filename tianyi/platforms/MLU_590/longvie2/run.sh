#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --longvie2 -m tianyi.platforms.MLU_590.longvie2.infer "$@"
