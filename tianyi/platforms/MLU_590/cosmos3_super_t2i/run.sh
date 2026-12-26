#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --cosmos3-super -m tianyi.platforms.MLU_590.cosmos3_super_t2i.infer "$@"
