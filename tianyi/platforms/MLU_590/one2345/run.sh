#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --one2345 -m tianyi.platforms.MLU_590.one2345.infer "$@"
