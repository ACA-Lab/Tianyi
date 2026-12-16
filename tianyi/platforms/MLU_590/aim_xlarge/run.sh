#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --aim -m tianyi.platforms.MLU_590.aim_xlarge.infer "$@"
