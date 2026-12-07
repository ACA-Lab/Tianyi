#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --monst3r -m tianyi.platforms.MLU_590.monst3r.infer "$@"
