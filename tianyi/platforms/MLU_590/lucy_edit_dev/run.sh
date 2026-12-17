#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --lucy-edit -m tianyi.platforms.MLU_590.lucy_edit_dev.infer "$@"
