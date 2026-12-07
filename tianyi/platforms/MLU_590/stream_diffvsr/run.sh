#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --stream-diffvsr -m tianyi.platforms.MLU_590.stream_diffvsr.infer "$@"
