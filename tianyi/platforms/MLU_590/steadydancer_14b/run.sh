#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --steadydancer -m tianyi.platforms.MLU_590.steadydancer_14b.infer "$@"
