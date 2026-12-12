#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ref2font -m tianyi.platforms.MLU_590.ref2font_v3.infer "$@"
