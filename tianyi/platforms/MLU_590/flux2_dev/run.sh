#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --imgedit-rotary-451-original -m tianyi.platforms.MLU_590.flux2_dev.infer "$@"
