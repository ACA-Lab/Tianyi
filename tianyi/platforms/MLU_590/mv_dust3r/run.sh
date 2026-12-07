#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --mv-dust3r -m tianyi.platforms.MLU_590.mv_dust3r.infer "$@"
