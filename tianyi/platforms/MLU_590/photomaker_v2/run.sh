#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --photomaker-v2 -m tianyi.platforms.MLU_590.photomaker_v2.infer "$@"
