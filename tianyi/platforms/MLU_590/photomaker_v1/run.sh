#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --photomaker-v1 -m tianyi.platforms.MLU_590.photomaker_v1.infer "$@"
