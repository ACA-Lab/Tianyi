#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hi3d -m tianyi.platforms.MLU_590.hi3d.infer "$@"
