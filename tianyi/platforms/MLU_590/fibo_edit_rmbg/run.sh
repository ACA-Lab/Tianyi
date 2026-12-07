#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --fibo-edit -m tianyi.platforms.MLU_590.fibo_edit_rmbg.infer "$@"
