#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --linum-v2 -m tianyi.platforms.MLU_590.linum_v2_720p.infer "$@"
