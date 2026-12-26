#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --soulx-flashhead -m tianyi.platforms.MLU_590.soulx_flashhead.infer "$@"
