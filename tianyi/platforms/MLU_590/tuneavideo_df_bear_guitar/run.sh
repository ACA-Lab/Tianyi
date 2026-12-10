#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --tuneavideo-011 -m tianyi.platforms.MLU_590.tuneavideo_df_bear_guitar.infer "$@"
