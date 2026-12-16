#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --sd21-inversion030 -m tianyi.platforms.MLU_590.kipaki_egyptian_scifi.infer "$@"
