#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --swin2sr -m tianyi.platforms.MLU_590.swin2sr_lightweight_x2.infer "$@"
