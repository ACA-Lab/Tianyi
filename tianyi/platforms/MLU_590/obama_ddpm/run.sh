#!/usr/bin/env bash
set -eu

root=$(cd "$(dirname "$0")/../../../.." && pwd)
exec "$root/scripts/run_mlu590.sh" --ddpm032 -m tianyi.platforms.MLU_590.obama_ddpm.infer "$@"
