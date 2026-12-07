#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --pool3-fid -m tianyi.platforms.MLU_590.forza_ia.infer "$@"
