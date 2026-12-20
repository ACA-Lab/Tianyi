#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --up2you -m tianyi.platforms.MLU_590.up2you.infer "$@"
