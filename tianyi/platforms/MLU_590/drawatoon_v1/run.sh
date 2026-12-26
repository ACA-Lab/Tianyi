#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --drawatoon -m tianyi.platforms.MLU_590.drawatoon_v1.infer "$@"
