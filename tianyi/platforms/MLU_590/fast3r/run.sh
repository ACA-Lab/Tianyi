#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --fast3r -m tianyi.platforms.MLU_590.fast3r.infer "$@"
