#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pi3 -m tianyi.platforms.MLU_590.pi3x.infer "$@"
