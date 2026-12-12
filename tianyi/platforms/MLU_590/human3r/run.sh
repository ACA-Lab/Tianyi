#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --human3r -m tianyi.platforms.MLU_590.human3r.infer "$@"
