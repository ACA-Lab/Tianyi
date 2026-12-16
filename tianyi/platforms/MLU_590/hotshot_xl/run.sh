#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --hotshot-xl -m tianyi.platforms.MLU_590.hotshot_xl.infer "$@"
