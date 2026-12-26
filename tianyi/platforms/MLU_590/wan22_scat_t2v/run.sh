#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --wan22-scat-t2v -m tianyi.platforms.MLU_590.wan22_scat_t2v.infer "$@"
