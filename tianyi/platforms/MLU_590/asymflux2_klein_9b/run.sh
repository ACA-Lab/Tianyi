#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --asymflux2-klein -m tianyi.platforms.MLU_590.asymflux2_klein_9b.infer "$@"
