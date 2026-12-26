#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --tryoffanyone -m tianyi.platforms.MLU_590.tryoffanyone.infer "$@"
