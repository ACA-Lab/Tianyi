#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --meissonic -m tianyi.platforms.MLU_590.meissonic.infer "$@"
