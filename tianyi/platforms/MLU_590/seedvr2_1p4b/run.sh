#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --seedvr2-1p4b -m tianyi.platforms.MLU_590.seedvr2_1p4b.infer "$@"
