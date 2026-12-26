#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --one-to-all-14b -m tianyi.platforms.MLU_590.one_to_all_14b.infer "$@"
