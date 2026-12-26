#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --flashvsr -m tianyi.platforms.MLU_590.flashvsr_v11_tiny.infer "$@"
