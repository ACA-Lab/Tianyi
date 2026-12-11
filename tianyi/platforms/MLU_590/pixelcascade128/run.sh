#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pixelcascade128 -m tianyi.platforms.MLU_590.pixelcascade128.infer "$@"
