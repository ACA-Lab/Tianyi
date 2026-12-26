#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --craftsman -m tianyi.platforms.MLU_590.craftsman.infer "$@"
