#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --bitdance -m tianyi.platforms.MLU_590.bitdance_14b_16x.infer "$@"
