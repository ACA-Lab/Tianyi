#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --tuneavideo-018-tr426 -m tianyi.platforms.MLU_590.tuneavideo_bear_guitar.infer "$@"
