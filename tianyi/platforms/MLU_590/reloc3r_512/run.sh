#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --reloc3r -m tianyi.platforms.MLU_590.reloc3r_512.infer "$@"
